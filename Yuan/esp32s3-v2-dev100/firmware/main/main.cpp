#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
#include "driver/uart.h"
#include "esp_app_desc.h"
#include "esp_chip_info.h"
#include "esp_flash.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_partition.h"
#include "esp_psram.h"
#include "esp_system.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "cJSON.h"
#include "mbedtls/sha256.h"
#include "dl_model_base.hpp"
#include "model_info.h"

static constexpr uart_port_t PORT = UART_NUM_0;
static constexpr size_t IMAGE_BYTES = 112 * 112 * 3;
static dl::Model *model = nullptr;
static dl::TensorBase *input = nullptr, *output = nullptr;
static uint8_t *image = nullptr;
static float reference[512];
static bool referenceReady = false, ready = false, debugEmbeddings = false, nhwc = false, modelHashVerified = false;
static double loadMs = 0.0;
static bool traceEnabled = false;

static void send(cJSON *value) {
    char *text = cJSON_PrintUnformatted(value);
    if (text) { uart_write_bytes(PORT, text, strlen(text)); uart_write_bytes(PORT, "\n", 1); cJSON_free(text); }
    cJSON_Delete(value);
}
static void error(const char *message) {
    cJSON *j = cJSON_CreateObject(); cJSON_AddStringToObject(j, "event", "error");
    cJSON_AddStringToObject(j, "error", message); send(j);
}
static void resources(cJSON *j) {
    cJSON_AddNumberToObject(j, "internal_free_bytes", heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
    cJSON_AddNumberToObject(j, "internal_min_free_bytes", heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
    cJSON_AddNumberToObject(j, "internal_largest_block_bytes", heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
    cJSON_AddNumberToObject(j, "psram_free_bytes", heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
    cJSON_AddNumberToObject(j, "psram_min_free_bytes", heap_caps_get_minimum_free_size(MALLOC_CAP_SPIRAM));
}
static void status() {
    esp_chip_info_t chip; esp_chip_info(&chip);
    uint32_t flash = 0; esp_flash_get_size(nullptr, &flash);
    cJSON *j = cJSON_CreateObject();
    cJSON_AddStringToObject(j, "event", "status"); cJSON_AddBoolToObject(j, "ready", ready);
    cJSON_AddStringToObject(j, "chip", "ESP32-S3"); cJSON_AddNumberToObject(j, "cores", chip.cores);
    cJSON_AddNumberToObject(j, "cpu_mhz", CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ);
    cJSON_AddStringToObject(j, "sdk", esp_get_idf_version());
    cJSON_AddStringToObject(j, "framework", "ESP-DL-3.3.16");
    cJSON_AddStringToObject(j, "runtime_mode", "single_core");
    cJSON_AddStringToObject(j, "model", MODEL_NAME); cJSON_AddStringToObject(j, "source_sha256", SOURCE_SHA256);
    cJSON_AddStringToObject(j, "model_sha256", MODEL_SHA256); cJSON_AddBoolToObject(j, "model_hash_verified", modelHashVerified);
    cJSON_AddNumberToObject(j, "model_bytes", MODEL_BYTES); cJSON_AddNumberToObject(j, "flash_bytes", flash);
    cJSON_AddNumberToObject(j, "psram_bytes", esp_psram_get_size()); cJSON_AddNumberToObject(j, "model_load_ms", loadMs);
    cJSON_AddStringToObject(j, "wire_format", "112x112 BGR uint8");
    cJSON_AddStringToObject(j, "input_layout", nhwc ? "NHWC" : "NCHW");
    cJSON_AddBoolToObject(j, "reference_ready", referenceReady); cJSON_AddBoolToObject(j, "debug_embeddings", debugEmbeddings);
    cJSON_AddBoolToObject(j, "threshold_used", false); cJSON_AddNumberToObject(j, "uart_baud", 921600);
    if (input && output) {
        cJSON *shape = cJSON_AddArrayToObject(j, "input_shape");
        for (int v : input->shape) cJSON_AddItemToArray(shape, cJSON_CreateNumber(v));
        cJSON_AddNumberToObject(j, "input_dtype", input->dtype); cJSON_AddNumberToObject(j, "input_exponent", input->get_exponent());
        cJSON_AddNumberToObject(j, "output_dtype", output->dtype); cJSON_AddNumberToObject(j, "output_exponent", output->get_exponent());
    }
    resources(j); send(j);
}
static uint32_t crc32(const uint8_t *data, size_t count) {
    uint32_t crc = 0xffffffff;
    for (size_t i = 0; i < count; ++i) {
        crc ^= data[i];
        for (int b = 0; b < 8; ++b) crc = (crc >> 1) ^ (0xedb88320U & (0U - (crc & 1U)));
    }
    return ~crc;
}
static bool verifyModelBytes() {
    const esp_partition_t *partition = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, ESP_PARTITION_SUBTYPE_ANY, "model");
    if (!partition || partition->size < MODEL_BYTES) return false;
    const void *mapped = nullptr; esp_partition_mmap_handle_t handle;
    if (esp_partition_mmap(partition, 0, MODEL_BYTES, ESP_PARTITION_MMAP_DATA, &mapped, &handle) != ESP_OK) return false;
    unsigned char hash[32];
    int result = mbedtls_sha256(static_cast<const unsigned char *>(mapped), MODEL_BYTES, hash, 0);
    esp_partition_munmap(handle);
    char hex[65];
    for (int i = 0; i < 32; ++i) snprintf(hex + i * 2, 3, "%02x", hash[i]);
    hex[64] = 0;
    return result == 0 && strcmp(hex, MODEL_SHA256) == 0;
}
static bool fillInput() {
    if (input->exponent.channel_size() != 1) return false;
    for (int p = 0; p < 112 * 112; ++p) {
        for (int c = 0; c < 3; ++c) {
            const float value = static_cast<float>(image[p * 3 + 2 - c]) / 127.5f - 1.0f;
            const int index = nhwc ? p * 3 + c : c * 112 * 112 + p;
            if (input->dtype == dl::DATA_TYPE_INT8)
                static_cast<int8_t *>(input->data)[index] = dl::quantize<int8_t>(value, DL_RESCALE(input->get_exponent()));
            else if (input->dtype == dl::DATA_TYPE_INT16)
                static_cast<int16_t *>(input->data)[index] = dl::quantize<int16_t>(value, DL_RESCALE(input->get_exponent()));
            else if (input->dtype == dl::DATA_TYPE_FLOAT)
                static_cast<float *>(input->data)[index] = value;
            else return false;
        }
    }
    return true;
}
static bool getFeature(float *raw, float *normalized) {
    if (output->exponent.channel_size() != 1) return false;
    double norm = 0.0;
    for (int i = 0; i < 512; ++i) {
        if (output->dtype == dl::DATA_TYPE_INT8)
            raw[i] = dl::dequantize(static_cast<int8_t *>(output->data)[i], DL_SCALE(output->get_exponent()));
        else if (output->dtype == dl::DATA_TYPE_INT16)
            raw[i] = dl::dequantize(static_cast<int16_t *>(output->data)[i], DL_SCALE(output->get_exponent()));
        else if (output->dtype == dl::DATA_TYPE_FLOAT)
            raw[i] = static_cast<float *>(output->data)[i];
        else return false;
        if (!std::isfinite(raw[i])) return false;
        norm += static_cast<double>(raw[i]) * raw[i];
    }
    if (!std::isfinite(norm) || norm <= 0.0) return false;
    for (int i = 0; i < 512; ++i) normalized[i] = static_cast<float>(raw[i] / std::sqrt(norm));
    return true;
}
static void command(const char *line) {
    if (strcmp(line, "TRACE 1") == 0 || strcmp(line, "TRACE 0") == 0) { traceEnabled = line[6] == '1'; status(); return; }
    if (strcmp(line, "STATUS") == 0) { status(); return; }
    if (strcmp(line, "CLEAR") == 0) { referenceReady = false; status(); return; }
    if (strcmp(line, "DEBUG 1") == 0 || strcmp(line, "DEBUG 0") == 0) {
        debugEmbeddings = line[6] == '1'; status(); return;
    }
    char operation[12], sample[40]; unsigned long count, checksum;
    if (sscanf(line, "%11s %39s %lu %lx", operation, sample, &count, &checksum) != 4 || count != IMAGE_BYTES ||
        (strcmp(operation, "ENROLL") && strcmp(operation, "COSINE"))) { error("invalid_command"); return; }
    const bool enroll = strcmp(operation, "ENROLL") == 0;
    if (!ready || (!enroll && !referenceReady)) { error("model_or_reference_not_ready"); return; }
    if (enroll) referenceReady = false;
    const int64_t requestStart = esp_timer_get_time();
    cJSON *ack = cJSON_CreateObject(); cJSON_AddStringToObject(ack, "event", "ready_for_image");
    cJSON_AddStringToObject(ack, "sample_id", sample); cJSON_AddNumberToObject(ack, "bytes", count); send(ack);
    size_t received = 0; const int64_t receiveStart = esp_timer_get_time();
    while (received < count && esp_timer_get_time() - receiveStart < 20000000) {
        int n = uart_read_bytes(PORT, image + received, count - received, pdMS_TO_TICKS(100));
        if (n > 0) received += n;
    }
    const double receiveMs = (esp_timer_get_time() - receiveStart) / 1000.0;
    if (received != count || crc32(image, received) != static_cast<uint32_t>(checksum)) { uart_flush_input(PORT); error("image_length_or_crc_error"); return; }
    const int64_t prepStart = esp_timer_get_time();
    if (!fillInput()) { error("unsupported_input_tensor"); return; }
    const double preprocessMs = (esp_timer_get_time() - prepStart) / 1000.0;
    uint32_t inputChecksum = crc32(static_cast<uint8_t *>(input->data), input->get_bytes());
    int firstInput[12];
    for (int i = 0; i < 12; ++i) firstInput[i] = static_cast<int8_t *>(input->data)[i];
    cJSON *busy = cJSON_CreateObject(); cJSON_AddStringToObject(busy, "event", "inferencing");
    cJSON_AddStringToObject(busy, "sample_id", sample); send(busy);
    const int64_t inferStart = esp_timer_get_time();
    if (traceEnabled) {
        auto *fbsModel = model->get_fbs_model();
        fbsModel->load_map();
        auto nodes = fbsModel->topological_sort();
        for (int n = 0; n < nodes.size(); ++n) {
            model->run(nodes.size(), n, dl::RUNTIME_MODE_SINGLE_CORE);
            std::vector<std::string> ins, outs;
            fbsModel->get_operation_inputs_and_outputs(nodes[n], ins, outs);
            for (const auto &name : outs) {
                auto *t = model->get_intermediate(name);
                if (!t) t = model->get_output(name);
                if (!t) continue;
                cJSON *j = cJSON_CreateObject(); cJSON_AddStringToObject(j, "event", "trace");
                cJSON_AddStringToObject(j, "node", nodes[n].c_str()); cJSON_AddStringToObject(j, "tensor", name.c_str());
                cJSON_AddNumberToObject(j, "crc32", crc32(static_cast<uint8_t *>(t->data), t->get_bytes()));
                cJSON_AddNumberToObject(j, "exponent", t->get_exponent()); cJSON_AddNumberToObject(j, "dtype", t->dtype);
                cJSON *shape = cJSON_AddArrayToObject(j, "shape");
                for (int v : t->shape) cJSON_AddItemToArray(shape, cJSON_CreateNumber(v));
                cJSON *first = cJSON_AddArrayToObject(j, "first8");
                for (int i = 0; i < std::min(t->size, 8); ++i) cJSON_AddItemToArray(first, cJSON_CreateNumber(static_cast<int8_t *>(t->data)[i]));
                send(j);
            }
        }
    } else model->run(dl::RUNTIME_MODE_SINGLE_CORE);
    const double inferenceMs = (esp_timer_get_time() - inferStart) / 1000.0;
    float raw[512], feature[512]; const int64_t normalizeStart = esp_timer_get_time();
    if (!getFeature(raw, feature)) { error("invalid_output_feature"); return; }
    const double normalizeMs = (esp_timer_get_time() - normalizeStart) / 1000.0;
    const int64_t compareStart = esp_timer_get_time(); double similarity = 0.0;
    if (enroll) { memcpy(reference, feature, sizeof(reference)); referenceReady = true; }
    else for (int i = 0; i < 512; ++i) similarity += static_cast<double>(reference[i]) * feature[i];
    const double cosineMs = (esp_timer_get_time() - compareStart) / 1000.0;
    cJSON *result = cJSON_CreateObject(); cJSON_AddStringToObject(result, "event", "result");
    cJSON_AddStringToObject(result, "operation", operation); cJSON_AddStringToObject(result, "sample_id", sample);
    cJSON_AddStringToObject(result, "execution_status", "ok"); cJSON_AddNumberToObject(result, "image_crc32", checksum);
    cJSON_AddNumberToObject(result, "receive_ms", receiveMs); cJSON_AddNumberToObject(result, "preprocess_ms", preprocessMs);
    cJSON_AddNumberToObject(result, "inference_ms", inferenceMs); cJSON_AddNumberToObject(result, "normalize_ms", normalizeMs);
    cJSON_AddNumberToObject(result, "cosine_ms", cosineMs);
    cJSON_AddNumberToObject(result, "board_request_ms", (esp_timer_get_time() - requestStart) / 1000.0);
    cJSON_AddStringToObject(result, "runtime_mode", "single_core");
    if (!enroll) cJSON_AddNumberToObject(result, "cosine_similarity", similarity);
    resources(result);
    if (debugEmbeddings) {
        cJSON_AddNumberToObject(result, "input_crc32", inputChecksum);
        cJSON *first = cJSON_AddArrayToObject(result, "input_first12");
        for (int v : firstInput) cJSON_AddItemToArray(first, cJSON_CreateNumber(v));
        cJSON *values = cJSON_AddArrayToObject(result, "raw_embedding");
        for (float v : raw) cJSON_AddItemToArray(values, cJSON_CreateNumber(v));
    }
    send(result);
}
extern "C" void app_main() {
    uart_config_t cfg = {.baud_rate = 921600, .data_bits = UART_DATA_8_BITS, .parity = UART_PARITY_DISABLE,
                         .stop_bits = UART_STOP_BITS_1, .flow_ctrl = UART_HW_FLOWCTRL_DISABLE, .source_clk = UART_SCLK_DEFAULT};
    ESP_ERROR_CHECK(uart_param_config(PORT, &cfg));
    ESP_ERROR_CHECK(uart_driver_install(PORT, 8192, 8192, 0, nullptr, 0));
    modelHashVerified = verifyModelBytes();
    if (modelHashVerified && esp_psram_get_size() >= 8 * 1024 * 1024) {
        image = static_cast<uint8_t *>(heap_caps_malloc(IMAGE_BYTES, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
        const int64_t start = esp_timer_get_time();
        model = new dl::Model("model", fbs::MODEL_LOCATION_IN_FLASH_PARTITION, 65536, dl::MEMORY_MANAGER_GREEDY, nullptr, true);
        loadMs = (esp_timer_get_time() - start) / 1000.0;
        if (image && model->is_built() && model->get_inputs().size() == 1 && model->get_outputs().size() == 1) {
            input = model->get_inputs().begin()->second; output = model->get_outputs().begin()->second;
            nhwc = input->shape == std::vector<int>({1, 112, 112, 3});
            ready = (nhwc || input->shape == std::vector<int>({1, 3, 112, 112})) && output->size == 512;
        }
    }
    status();
    char line[128]; size_t used = 0; bool overflow = false;
    for (;;) {
        uint8_t value;
        if (uart_read_bytes(PORT, &value, 1, pdMS_TO_TICKS(20)) <= 0) continue;
        if (value == '\n') {
            if (!overflow) { line[used] = 0; command(line); } else error("command_too_long");
            used = 0; overflow = false;
        } else if (value != '\r') {
            if (used + 1 < sizeof(line)) line[used++] = value; else overflow = true;
        }
    }
}
