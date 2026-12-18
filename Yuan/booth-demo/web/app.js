"use strict";

const $ = (selector) => document.querySelector(selector);
const frames = [...document.querySelectorAll(".frame[data-photo]")];
const video = $("#camera");
const parts = [];
const modelNames = {
  mobilefacenet_esp32s3_int8: "ESP32-S3 · INT8",
  mobilefacenet: "MobileFaceNet · PC",
  arcface: "ArcFace",
  facenet: "FaceNet",
  adaface: "AdaFace",
  magface: "MagFace",
};
const state = {
  config: null, port: "", camera: null, busy: false, inputBusy: false,
  inputTurn: 0, cameraTurn: 0, connecting: false, qualityPending: false, pendingBaseline: false,
};
const duration = (ms) => ms >= 1000 ? `${(ms / 1000).toFixed(2)} s` : `${Math.round(ms)} ms`;
const qualityMetrics = ["ssim", "lpips", "dists"];
let baseline = null;
const treatments = { jpeg75: "JPEG Q75", blur1: "高斯模糊 σ=1" };
const transformButtons = [...document.querySelectorAll("[data-transform]")];
let variantUrl = "";

for (const row of $("#software-models").children) {
  const label = document.createElement("span");
  label.className = "baseline-score";
  label.hidden = true;
  row.append(label);
}

function boardState(text, kind = "idle") {
  $("#board-state span").textContent = text;
  $("#board-state").dataset.state = kind;
}

function setNote(text, error = false) {
  $("#summary").textContent = text;
  $("#summary").toggleAttribute("data-error", error);
}

function updateButtons() {
  const blocked = state.busy || state.connecting || state.inputBusy;
  $("#shoot").disabled = blocked || (parts.length === 2 && !state.config);
  $("#shoot-label").textContent = parts.length === 2 ? (baseline ? "重跑原照" : "驗證原照") :
    state.camera ? `拍攝${parts.length === 0 ? "參考照 A" : "比對照 B"}` : "開啟相機";
  $("#pick").disabled = blocked || parts.length === 2;
  $("#capture-progress").textContent = `已取 ${parts.length} / 2 張`;
  $("#quality-actions").hidden = baseline === null;
  for (const button of transformButtons) button.disabled = blocked || state.qualityPending;
  $("#reset").disabled = state.busy;
  $("#settings").disabled = state.busy;
}

function reset() {
  state.inputTurn += 1;
  state.inputBusy = false;
  clearPhotos();
  $("#capture-help").textContent = "開啟相機，或選擇同一個人的兩張照片。";
  clearResult();
  updateButtons();
}

function stopCamera() {
  state.cameraTurn += 1;
  state.camera?.getTracks().forEach((track) => track.stop());
  state.camera = null;
  video.srcObject = null;
  video.hidden = true;
  frames.forEach((frame) => frame.classList.remove("active", "camera-ready"));
}

function putCameraInFrame() {
  if (!state.camera || parts.length === 2) return;
  const target = frames[parts.length];
  frames.forEach((frame) => {
    frame.classList.toggle("active", frame === target);
    frame.classList.remove("camera-ready");
  });
  target.querySelector(".image-area").append(video);
  video.hidden = false;
  if (video.readyState >= 2) target.classList.add("camera-ready");
}

async function openCamera() {
  const turn = ++state.cameraTurn;
  const input = ++state.inputTurn;
  state.inputBusy = true;
  $("#capture-help").textContent = "正在啟動相機。若瀏覽器詢問權限，請先允許使用相機。";
  updateButtons();
  try {
    if (!navigator.mediaDevices?.getUserMedia) throw new Error("瀏覽器沒有開放相機介面。");
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { width: { ideal: 1280 }, height: { ideal: 960 }, aspectRatio: { ideal: 4 / 3 } },
    });
    if (turn !== state.cameraTurn) {
      stream.getTracks().forEach((track) => track.stop());
      return;
    }
    state.camera = stream;
    video.srcObject = stream;
    putCameraInFrame();
    await video.play();
    if (turn === state.cameraTurn) {
      frames[parts.length].classList.add("camera-ready");
      $("#capture-help").textContent = "面向鏡頭，讓臉位於導引框內。";
    }
  } catch {
    if (turn === state.cameraTurn) {
      stopCamera();
      $("#capture-help").textContent = "相機無法啟動。確認瀏覽器與系統的相機權限，或改用選圖。";
    }
  } finally {
    finishInput(input);
  }
}

function finishInput(input) {
  if (input === state.inputTurn) {
    state.inputBusy = false;
    updateButtons();
    startPendingBaseline();
  }
}

function startPendingBaseline() {
  if (state.pendingBaseline && state.config && !state.inputBusy && !state.connecting) void run();
}

async function makeJpeg(source, crop = false) {
  const width = source.videoWidth || source.naturalWidth;
  const height = source.videoHeight || source.naturalHeight;
  if (!width || !height) throw new Error("照片還沒準備好。");
  const ratio = crop ? 4 / 3 : width / height;
  const areaWidth = Math.min(width, height * ratio);
  const areaHeight = areaWidth / ratio;
  const size = Math.min(1, 1280 / Math.max(areaWidth, areaHeight));
  const canvas = document.createElement("canvas");
  canvas.width = Math.max(1, Math.round(areaWidth * size));
  canvas.height = Math.max(1, Math.round(areaHeight * size));
  const ctx = canvas.getContext("2d");
  ctx.drawImage(source, (width - areaWidth) / 2, (height - areaHeight) / 2, areaWidth, areaHeight, 0, 0, canvas.width, canvas.height);
  return jpegBlob(canvas, .88);
}

function jpegBlob(canvas, quality) {
  return new Promise((resolve, reject) => {
    canvas.toBlob((blob) => blob ? resolve(blob) : reject(new Error("無法建立照片。")), "image/jpeg", quality);
  });
}

function addPhoto(jpeg) {
  if (parts.length === 2) return;
  const url = URL.createObjectURL(jpeg);
  const frame = frames[parts.length];
  const img = frame.querySelector("img");
  parts.push({ jpeg, url });
  img.src = url;
  img.hidden = false;
  frame.classList.add("filled");
  frame.classList.remove("camera-ready");
  if (parts.length === 2) {
    stopCamera();
    state.pendingBaseline = true;
    $("#capture-help").textContent = "兩張照片已就緒，開始驗證原照。";
  } else {
    putCameraInFrame();
    $("#capture-help").textContent = "參考照已備妥，請再拍或選一張比對照。";
  }
  updateButtons();
}

function clearPhotos() {
  stopCamera();
  state.pendingBaseline = false;
  baseline = null;
  clearVariant();
  parts.splice(0).forEach(({ url }) => URL.revokeObjectURL(url));
  for (const frame of frames) {
    const img = frame.querySelector("img");
    img.removeAttribute("src");
    img.hidden = true;
    frame.classList.remove("filled");
  }
  $("#files").value = "";
}

function clearVariant() {
  if (variantUrl) URL.revokeObjectURL(variantUrl);
  variantUrl = "";
  state.qualityPending = false;
  $("#variant-photo").removeAttribute("src");
  $("#variant").hidden = true;
  $("#frames").removeAttribute("data-comparison");
  $("#quality-panel").hidden = true;
}

async function showVariant(photo, treatment) {
  clearVariant();
  const url = URL.createObjectURL(photo);
  variantUrl = url;
  $("#variant-photo").src = url;
  $("#variant").hidden = false;
  $("#variant-label").textContent = treatment;
  state.qualityPending = true;
  $("#frames").setAttribute("data-comparison", "");
  $("#quality-panel").hidden = false;
  $("#quality-note").textContent = "正在量測這一組 B 與 B′。";
  for (const key of qualityMetrics) $("#quality-" + key).textContent = "—";

  let metrics = {};
  let errorText = "";
  try {
    const [original, processed] = await Promise.all([encoded(parts[1].jpeg), encoded(photo)]);
    const response = await request("/api/quality", { original, processed });
    ({ metrics } = await response.json());
  } catch (error) {
    errorText = error.message;
  }
  if (variantUrl !== url) return;
  for (const key of qualityMetrics) $("#quality-" + key).textContent = metrics[key]?.toFixed(4) ?? "未量測";
  $("#quality-note").textContent = errorText || (qualityMetrics.every((key) => key in metrics)
    ? "SSIM 越高越相似，LPIPS 與 DISTS 越低越相似。"
    : "未量測的指標需要對應的品質套件或權重。");
  state.qualityPending = false;
  updateButtons();
}

function flow(id, value) {
  const element = $("#" + id);
  if (value) element.dataset.flow = value;
  else delete element.dataset.flow;
}

function clearResult(treatment = "") {
  const comparing = Boolean(treatment);
  $("#mode").textContent = parts.length === 2 ? (treatment || "原照驗證") : "等待照片";
  delete $(".workspace").dataset.run;
  for (const id of ["input-link", "align-node", "fork", "enroll", "compare"]) flow(id);
  $("#align-state").textContent = "等待開始";
  for (const id of ["board-score", "inference", "roundtrip"]) $("#" + id).textContent = "—";
  $("#threshold").textContent = "判定門檻";
  $("#board-verdict").textContent = "待命";
  $("#flow-probe").textContent = comparing ? "B′" : "B";
  $("#flow-source").textContent = comparing ? "處理後複驗" : "原照驗證";
  showBaseline($("#board-baseline"), "board", comparing);
  for (const row of $("#software-models").children) {
    delete row.dataset.flow;
    delete row.dataset.changed;
    row.querySelector(".model-status").textContent = "待命";
    row.querySelector(".model-status").removeAttribute("aria-label");
    row.querySelector("output").textContent = "—";
    showBaseline(row.querySelector(".baseline-score"), row.dataset.model, comparing);
    row.removeAttribute("title");
  }
  setNote("執行後，分數會隨各個模型完成陸續出現。");
}

function showBaseline(element, model, comparing) {
  const original = baseline?.get(model);
  element.hidden = !comparing;
  element.textContent = original ? `原照 ${original.score.toFixed(4)} · ${original.accepted ? "通過" : "未通過"}` : "原照未出分";
}

function verdict(result, original) {
  if (original && original.accepted !== result.accepted) return result.accepted ? "改判通過" : "改判未通過";
  return result.accepted ? "通過" : "低於門檻";
}

function showModel(message, comparing) {
  const row = [...$("#software-models").children].find((node) => node.dataset.model === message.model);
  if (!row) return;
  const status = row.querySelector(".model-status");
  if (message.stage === "model_start") {
    row.dataset.flow = "active";
    status.textContent = "計算中";
  } else if (message.stage === "model_error") {
    row.dataset.flow = "error";
    status.textContent = "未完成";
    row.title = message.error;
    status.setAttribute("aria-label", message.error);
    const meta = row.querySelector(".baseline-score");
    meta.hidden = false;
    meta.textContent = comparing ? `${meta.textContent} · ${message.error}` : message.error;
  } else {
    const result = message.result;
    const original = comparing ? baseline?.get(message.model) : undefined;
    row.dataset.flow = result.accepted ? "done" : "below";
    row.toggleAttribute("data-changed", Boolean(original && original.accepted !== result.accepted));
    status.textContent = verdict(result, original);
    row.querySelector("output").textContent = result.score.toFixed(4);
    row.title = `門檻 ${result.threshold.toFixed(4)} · ${duration(result.ms)}`;
    status.setAttribute("aria-label", `${status.textContent}，${row.title}`);
    const meta = row.querySelector(".baseline-score");
    meta.hidden = false;
    const limit = `門檻 ${result.threshold.toFixed(4)}`;
    meta.textContent = comparing ? `${meta.textContent} · ${limit}` : limit;
  }
}

function showBoard(result, comparing) {
  flow("enroll", "done");
  flow("compare", "done");
  $("#board-score").textContent = result.score.toFixed(4);
  $("#threshold").textContent = "門檻 " + result.threshold.toFixed(4);
  $("#board-verdict").textContent = verdict(result, comparing ? baseline?.get("board") : undefined);
  $("#inference").textContent = duration(result.inference_ms);
  $("#roundtrip").textContent = duration(result.requests_ms);
}

function showEvent(message, comparing, results) {
  switch (message.stage) {
    case "align":
      flow("input-link", "active");
      flow("align-node", "active");
      $("#align-state").textContent = "處理中";
      $(".workspace").dataset.run = "input";
      setNote("正在讀取這一輪的兩張照片。");
      break;
    case "split":
      flow("input-link", "done");
      flow("align-node", "done");
      flow("fork", "active");
      $("#align-state").textContent = duration(message.prepare_ms);
      $(".workspace").dataset.run = "split";
      setNote("各模型開始偵測人臉並比對。");
      break;
    case "board_align":
      $("#board-verdict").textContent = "板端對齊中";
      break;
    case "enroll":
      flow("enroll", "active");
      $("#board-verdict").textContent = "註冊中";
      break;
    case "compare":
      flow("enroll", "done");
      flow("compare", "active");
      $("#board-verdict").textContent = "比對中";
      break;
    case "board_result":
      results.set("board", message.result);
      showBoard(message.result, comparing);
      break;
    case "board_error":
      if ($("#enroll").dataset.flow === "active") flow("enroll");
      flow("compare");
      $("#board-verdict").textContent = message.error;
      break;
    case "model_result":
      results.set(message.model, message.result);
      showModel(message, comparing);
      break;
    case "model_start":
    case "model_error":
      showModel(message, comparing);
      break;
  }
}

function encoded(photo) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result.split(",")[1]);
    reader.onerror = () => reject(new Error("無法讀取照片。"));
    reader.readAsDataURL(photo);
  });
}

async function request(path, data) {
  const response = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(data),
    signal: AbortSignal.timeout(90000),
  });
  if (!response.ok) {
    const message = await response.json();
    throw new Error(message.error || "本機服務未能完成操作。");
  }
  return response;
}

async function run(condition) {
  if (state.busy || state.connecting || state.inputBusy || !state.config || parts.length !== 2) return;
  const treatment = treatments[condition];
  const comparing = Boolean(treatment);
  if (comparing && (baseline === null || state.qualityPending)) return;
  if (!comparing) {
    state.pendingBaseline = false;
    baseline = null;
    clearVariant();
  }
  state.busy = true;
  $("#capture-help").textContent = comparing ? `正在重新驗證 · ${treatment}` : "正在驗證原照，結果會逐一出現。";
  updateButtons();
  const started = performance.now();
  const results = new Map();
  try {
    let probePhoto = parts[1].jpeg;
    if (comparing) {
      setNote(`正在處理 B · ${treatment}`);
      $(".workspace").dataset.run = "transform";
      const transformed = await request("/api/transform", { condition, probe: await encoded(probePhoto) });
      probePhoto = await transformed.blob();
      void showVariant(probePhoto, treatment);
    }
    clearResult(treatment);
    const [reference, probe] = await Promise.all([encoded(parts[0].jpeg), encoded(probePhoto)]);
    const response = await request("/api/verify", { port: state.port, reference, probe });
    let complete = false;
    let buffer = "";
    const decoder = new TextDecoder();
    const reader = response.body.getReader();
    try {
      while (true) {
        const { value, done } = await reader.read();
        buffer += done ? decoder.decode() : decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop();
        for (const line of lines.filter(Boolean)) {
          const message = JSON.parse(line);
          if (message.stage === "error") throw new Error(message.error);
          if (message.stage === "done") complete = true;
          else showEvent(message, comparing, results);
        }
        if (done) break;
      }
    } finally {
      reader.releaseLock();
    }
    if (!complete) throw new Error("本機服務未送回完整結果，請重試。");
    flow("fork", "done");
    if (!comparing) baseline = results;
    $(".workspace").dataset.run = "done";
    const board = results.has("board");
    const scores = results.size - Number(board);
    const changed = [...results].filter(([model, result]) => {
      const original = baseline?.get(model);
      return original && original.accepted !== result.accepted;
    }).length;
    const boardSummary = board ? "實板已出分" : "實板未出分";
    const comparison = comparing ? ` · ${changed} 端改判` : "";
    setNote(`電腦端 ${scores}/4 已出分 · ${boardSummary}${comparison} · ${duration(performance.now() - started)}`, !results.size);
    $("#capture-help").textContent = results.size
      ? (comparing ? "複驗完成，可以選另一種影像處理。" : "原照驗證完成，可以選一種影像處理。")
      : "這輪未出分。請查看各模型原因，或重拍兩張照片。";
  } catch (error) {
    for (const id of ["input-link", "align-node", "fork", "enroll", "compare"]) {
      if ($("#" + id).dataset.flow === "active") flow(id);
    }
    delete $(".workspace").dataset.run;
    $("#align-state").textContent = "本輪中止";
    setNote(error.name === "TimeoutError" ? "本機運算未及時完成，請重新確認設備與軟體環境。" : error.message, true);
    $("#capture-help").textContent = $("#summary").textContent;
  } finally {
    state.busy = false;
    updateButtons();
  }
}

function method(name) {
  const data = state.config.evidence.cohort[name];
  $("#cohort").textContent = `Development 100 · ${data.platforms} 個評估端共同 ${data.n} 位身份`;
  $("#methods").querySelectorAll("button").forEach((button) => {
    button.setAttribute("aria-pressed", String(button.textContent === name));
  });
  $("#compare-grid").replaceChildren(...Object.entries(modelNames).map(([key, label]) => {
    const cell = document.createElement("div");
    cell.className = "archive-model";
    const title = document.createElement("p");
    title.textContent = label;
    const count = document.createElement("strong");
    if (Object.hasOwn(data.success, key)) count.textContent = `${data.success[key]} / ${data.n}`;
    else {
      count.className = "missing";
      count.textContent = "未量測";
    }
    cell.append(title, count);
    return cell;
  }));
}

function setDeviceNote(message, error = false) {
  $("#device-note").textContent = message;
  $("#device-note").toggleAttribute("data-error", error);
}

async function scan() {
  $("#scan").disabled = true;
  $("#connect").disabled = true;
  try {
    const response = await fetch("/api/config", { signal: AbortSignal.timeout(5000) });
    if (!response.ok) throw new Error("本機服務無法讀取。");
    state.config = await response.json();
    $("#pc-assets").textContent = `${state.config.model_assets.length} / 4 有權重`;
    const picker = $("#device-port");
    const chosen = state.port || picker.value || state.config.default_port;
    picker.replaceChildren(...state.config.ports.map((port) => new Option(port, port)));
    if (state.config.ports.includes(chosen)) picker.value = chosen;
    if (!state.config.board_available) {
      boardState("本機驗證 · 未接板");
      setDeviceNote("本機可用電腦端模型驗證。Windows 可透過有線實板模式加入 ESP32-S3。");
    } else if (!state.config.ports.length) {
      state.port = "";
      boardState("等待接板");
      setDeviceNote("插上 USB 資料線後，按「重新掃描」。");
    } else {
      if (!state.config.ports.includes(state.port)) {
        state.port = "";
        boardState("等待確認序列埠");
      }
      setDeviceNote("選擇 USB 序列埠並確認。請關閉佔用序列埠的終端或監看程式。");
    }
    if (!state.config.model_assets.length) {
      setNote("相機可先拍攝。模型權重就緒後才會顯示驗證分數。");
    }
    if (!$("#methods").childElementCount) {
      const names = Object.keys(state.config.evidence.cohort);
      for (const name of names) {
        const button = document.createElement("button");
        button.type = "button";
        button.className = "method";
        button.textContent = name;
        button.addEventListener("click", () => method(name));
        $("#methods").append(button);
      }
      method(names[0]);
    }
  } catch (error) {
    state.port = "";
    boardState("服務無法連線", "error");
    setDeviceNote(error.message, true);
  } finally {
    $("#scan").disabled = false;
    $("#connect").disabled = !$("#device-port").value;
    updateButtons();
    startPendingBaseline();
  }
}

async function connect() {
  const port = $("#device-port").value;
  if (!port || state.connecting) return;
  state.connecting = true;
  $("#connect").disabled = true;
  $("#scan").disabled = true;
  setDeviceNote(`正在確認 ${port}…`);
  updateButtons();
  try {
    const response = await request("/api/board", { port });
    const board = await response.json();
    state.port = port;
    boardState(`${board.chip} 已就緒 · ${port}`, "live");
    setDeviceNote("ESP32-S3 已就緒，板上 INT8 模型校驗通過。");
    $("#device-dialog").close();
    if (parts.length === 2) $("#capture-help").textContent = "照片已備妥，可以開始實板驗證。";
  } catch (error) {
    state.port = "";
    boardState("板子未就緒", "error");
    setDeviceNote(error.message, true);
  } finally {
    state.connecting = false;
    $("#connect").disabled = false;
    $("#scan").disabled = false;
    updateButtons();
    startPendingBaseline();
  }
}

$("#shoot").addEventListener("click", async () => {
  if (parts.length === 2) return run();
  if (!state.camera) {
    $("#shoot").disabled = true;
    return openCamera();
  }
  const turn = state.cameraTurn;
  const input = ++state.inputTurn;
  state.inputBusy = true;
  updateButtons();
  try {
    const photo = await makeJpeg(video, true);
    if (turn === state.cameraTurn) addPhoto(photo);
  } catch (error) {
    if (input === state.inputTurn) $("#capture-help").textContent = error.message;
  } finally {
    finishInput(input);
  }
});

$("#pick").addEventListener("click", () => $("#files").click());
$("#files").addEventListener("change", async (event) => {
  const files = [...event.target.files].slice(0, 2 - parts.length);
  const turn = state.cameraTurn;
  const input = ++state.inputTurn;
  event.target.value = "";
  state.inputBusy = true;
  updateButtons();
  try {
    for (const file of files) {
      if (!file.type.startsWith("image/") || file.size > 20 * 1024 * 1024) throw new Error("請選擇 20 MB 以下的 JPG 或 PNG 照片。");
      const source = new Image();
      const url = URL.createObjectURL(file);
      try {
        source.src = url;
        await source.decode();
        const blob = await makeJpeg(source);
        if (turn !== state.cameraTurn) break;
        addPhoto(blob);
      } finally {
        URL.revokeObjectURL(url);
      }
    }
  } catch (error) {
    if (input === state.inputTurn) $("#capture-help").textContent = error.message;
  } finally {
    finishInput(input);
  }
});
$("#reset").addEventListener("click", reset);
for (const button of transformButtons) button.addEventListener("click", () => run(button.dataset.transform));
$("#settings").addEventListener("click", () => { $("#device-dialog").showModal(); scan(); });
$("#scan").addEventListener("click", scan);
$("#connect").addEventListener("click", connect);
window.addEventListener("pagehide", clearPhotos);
scan().then(() => { if ($("#device-port").value && state.config?.default_port === $("#device-port").value) connect(); });
