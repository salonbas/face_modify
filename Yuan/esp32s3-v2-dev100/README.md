# ESP32-S3 實板驗證 · V2 Development 100

本資料夾保存 ESP32-S3 N16R8 執行 MobileFaceNet INT8 的實測。固定 FAR＝1% 校準門檻為 `0.18536346591811334`。PGD 與 MI-FGSM 各完成 93 張正式攻擊圖，93 對乾淨照通過。六模型的共同身份數為 83 位。完整結果見 [實測報告](REPORT.md)。

| 資料 | 用途 |
|---|---|
| [board_results.csv](data/board_results.csv)、[serial.jsonl](data/serial.jsonl) | 逐張 cosine、計時、RAM 與板上原始回覆 |
| [per_identity_comparison.csv](data/per_identity_comparison.csv)、[model_comparison.csv](data/model_comparison.csv) | 六模型分數、門檻、攻擊成功率與共同分母 |
| [latency_summary.csv](data/latency_summary.csv)、[mobilefacenet_paired_summary.csv](data/mobilefacenet_paired_summary.csv) | 耗時分布及同源 MobileFaceNet 成對比較 |
| [input_audit.json](data/input_audit.json)、[threshold_far_1pct.json](data/threshold_far_1pct.json) | 輸入來源與 SHA-256、凍結門檻及校準分母 |
| [scripts/](scripts/)、[firmware/](firmware/) | Host 量測與統計工具、ESP32-S3 韌體原始碼 |

從這個目錄執行下面的 PowerShell 指令。Host 實測使用 Python 3.13，套件版本記於 `requirements.txt`。已有對應環境時，可直接用其 Python 執行。

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -B scripts/summarize_dev100.py --output recomputed
```

重算使用 `data/` 的實板資料與同倉庫 `Yeah` 正式結果。程式會核對串列紀錄中的輸入 CRC、cosine 與推論時間，並用逐筆分數重算原五模型的成功率。指定新目錄可保留歷史數據。

若要上板重測，需有燒錄本版 MobileFaceNet INT8 韌體的 ESP32-S3 N16R8、已授權的 LFW `images` 目錄及研究用 `det_500m.onnx`。原始照片、模型權重和韌體二進位檔需從既有研究環境取得，檔案規格與雜湊見 [model_info.json](data/model_info.json)、[input_audit.json](data/input_audit.json)。腳本直接讀取同倉庫 `Yeah` 的 V2 PGD／MI-FGSM PNG。

```powershell
.\.venv\Scripts\python.exe -B scripts/measure_dev100.py --port COM4 --source 'C:\data\lfw\images' --detector 'C:\assets\det_500m.onnx' --output rerun
.\.venv\Scripts\python.exe -B scripts/summarize_dev100.py --data rerun --output rerun-summary
```

加 `--prepare-only` 可先核對輸入並驗證前處理。韌體使用 ESP-IDF 5.5.6 和 ESP-DL 3.3.16，推論採 `single_core`。預期的 ESP-DL 模型 SHA-256 寫在 `firmware/main/model_info.h`，模型資料分割區從 `0x210000` 開始。
