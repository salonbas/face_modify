"use strict";

const $ = (selector) => document.querySelector(selector);
const frames = [...document.querySelectorAll(".frame")];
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
const state = { config: null, port: "", camera: null, mode: "sample", busy: false, cameraTurn: 0, connecting: false };
const duration = (ms) => ms >= 1000 ? `${(ms / 1000).toFixed(2)} s` : `${Math.round(ms)} ms`;

function boardState(text, kind = "idle") {
  $("#board-state span").textContent = text;
  $("#board-state").dataset.state = kind;
}

function setNote(text, error = false) {
  $("#summary").textContent = text;
  $("#summary").toggleAttribute("data-error", error);
}

function updateButtons() {
  const blocked = state.busy || state.connecting || !state.config;
  $("#shoot").disabled = blocked || (parts.length === 2 && !state.config.live);
  $("#shoot-label").textContent = parts.length === 2 ? "開始驗證" :
    state.camera ? `拍攝${parts.length === 0 ? "參考照" : "比對照"}` : "開啟相機";
  $("#pick").disabled = blocked || parts.length === 2;
  $("#run-sample").disabled = blocked;
  $("#run-sample span").textContent = state.busy && state.mode === "sample" ? "正在執行樣本" : "執行測試樣本";
  for (const id of ["reset", "settings", "sample-mode", "live-mode"]) $("#" + id).disabled = state.busy;
}

function setMode(mode) {
  if (state.busy) return;
  clearPhotos();
  state.mode = mode;
  const sample = mode === "sample";
  $("#frames").toggleAttribute("data-fixture", sample);
  $("#sample-actions").hidden = !sample;
  $("#live-actions").hidden = sample;
  $("#sample-mode").setAttribute("aria-pressed", String(sample));
  $("#live-mode").setAttribute("aria-pressed", String(!sample));
  $("#capture-help").textContent = sample ? "兩張虛構人物照片，搭配可重複的假資料。" :
    "兩張照片只在這台電腦處理，換下一位時可清除。";
  clearResult();
  updateButtons();
}

function stopCamera() {
  state.cameraTurn += 1;
  state.camera?.getTracks().forEach((track) => track.stop());
  state.camera = null;
  video.srcObject = null;
  video.hidden = true;
  frames.forEach((frame) => frame.classList.remove("active"));
}

function putCameraInFrame() {
  if (!state.camera || parts.length === 2) return;
  const target = frames[parts.length];
  frames.forEach((frame) => frame.classList.toggle("active", frame === target));
  target.querySelector(".image-area").append(video);
  video.hidden = false;
  video.play().catch(() => {});
}

async function openCamera() {
  const turn = ++state.cameraTurn;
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
    $("#capture-help").textContent = "請讓一位體驗者入鏡，正面看著鏡頭。";
  } catch {
    if (turn === state.cameraTurn) {
      $("#capture-help").textContent = "相機無法啟動。可以允許相機權限，或改用「選擇照片」。";
    }
  } finally {
    updateButtons();
  }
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
  return new Promise((resolve, reject) => {
    canvas.toBlob((blob) => blob ? resolve(blob) : reject(new Error("無法建立照片。")), "image/jpeg", .88);
  });
}

async function addPhoto(jpeg) {
  if (parts.length === 2) return;
  const url = URL.createObjectURL(jpeg);
  const frame = frames[parts.length];
  const img = frame.querySelector("img");
  parts.push({ jpeg, url });
  img.src = url;
  img.hidden = false;
  frame.classList.add("filled");
  if (parts.length === 2) {
    stopCamera();
    $("#capture-help").textContent = !state.config.live ? "照片已備妥。用 Windows 即時模式啟動後可驗證。" :
      state.port ? "照片已備妥。開始後兩路會各自回報。" : "可以先跑四個軟體模型。若要實板比對，請在設備設定連線。";
  } else {
    putCameraInFrame();
    $("#capture-help").textContent = "參考照已備妥，請再拍或選一張比對照。";
  }
  updateButtons();
}

function clearPhotos() {
  stopCamera();
  parts.splice(0).forEach(({ url }) => URL.revokeObjectURL(url));
  for (const frame of frames) {
    const img = frame.querySelector("img");
    img.removeAttribute("src");
    img.hidden = true;
    frame.classList.remove("filled");
  }
  $("#files").value = "";
}

function flow(id, value) {
  const element = $("#" + id);
  if (value) element.dataset.flow = value;
  else delete element.dataset.flow;
}

function clearResult(running = false) {
  const mode = $("#mode");
  mode.dataset.mode = state.mode === "sample" && running ? "sample-running" : state.mode;
  mode.textContent = state.mode === "sample" ? (running ? "假資料演示" : "樣本模式") : "現場驗證";
  for (const id of ["input-link", "align-node", "fork", "enroll", "compare"]) flow(id);
  $("#align-state").textContent = "等待開始";
  for (const id of ["board-score", "inference", "roundtrip"]) $("#" + id).textContent = "—";
  $("#threshold").textContent = "判定門檻";
  $("#board-verdict").textContent = "待命";
  for (const row of $("#software-models").children) {
    delete row.dataset.flow;
    row.querySelector(".model-status").textContent = "待命";
    row.querySelector(".model-status").removeAttribute("aria-label");
    row.querySelector("output").textContent = "—";
    row.removeAttribute("title");
  }
  setNote("執行後，分數會隨各個模型完成陸續出現。");
}

function showModel(message) {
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
  } else {
    const result = message.result;
    row.dataset.flow = result.accepted ? "done" : "below";
    status.textContent = result.accepted ? "通過" : "低於門檻";
    row.querySelector("output").textContent = result.score.toFixed(3);
    row.title = `門檻 ${result.threshold.toFixed(4)} · ${duration(result.ms)}`;
    status.setAttribute("aria-label", `${status.textContent}，${row.title}`);
  }
}

function showBoard(result) {
  flow("enroll", "done");
  flow("compare", "done");
  $("#board-score").textContent = result.score.toFixed(3);
  $("#threshold").textContent = "門檻 " + result.threshold.toFixed(4);
  $("#board-verdict").textContent = result.accepted ? "通過" : "低於門檻";
  $("#inference").textContent = duration(result.inference_ms);
  $("#roundtrip").textContent = duration(result.requests_ms);
}

function showEvent(message) {
  switch (message.stage) {
    case "align":
      flow("input-link", "active");
      flow("align-node", "active");
      $("#align-state").textContent = "處理中";
      setNote("正在讀取兩張照片並確認單一人臉。");
      break;
    case "split":
      flow("input-link", "done");
      flow("align-node", "done");
      flow("fork", "active");
      $("#align-state").textContent = duration(message.prepare_ms);
      setNote("電腦端與 ESP32-S3 各自回報。");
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
      showBoard(message.result);
      break;
    case "board_error":
      if ($("#enroll").dataset.flow === "active") flow("enroll");
      flow("compare");
      $("#board-verdict").textContent = message.error;
      break;
    case "model_start":
    case "model_result":
    case "model_error":
      showModel(message);
      break;
  }
}

function encoded(jpeg) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result.split(",")[1]);
    reader.onerror = () => reject(new Error("無法讀取照片。"));
    reader.readAsDataURL(jpeg);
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

async function run(mode) {
  if (state.busy || !state.config || (mode === "live" && (!state.config.live || parts.length !== 2))) return;
  state.busy = true;
  updateButtons();
  clearResult(true);
  const started = performance.now();
  try {
    let body = {};
    if (mode === "live") {
      const [reference, probe] = await Promise.all(parts.map(({ jpeg }) => encoded(jpeg)));
      body = { port: state.port, reference, probe };
    }
    const response = await request(mode === "sample" ? "/api/sample" : "/api/verify", body);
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
          else showEvent(message);
        }
        if (done) break;
      }
    } finally {
      reader.releaseLock();
    }
    if (!complete) throw new Error("本機服務未送回完整結果，請重試。");
    flow("fork", "done");
    if (mode === "sample") {
      $("#mode").dataset.mode = "sample-done";
      setNote("樣本完成。四個軟體分數與板上計時皆為示意，可檢查通過與低於門檻的兩種結果。");
    } else {
      const scores = [...$("#software-models").querySelectorAll("output")].filter((out) => out.textContent !== "—").length;
      const board = $("#board-score").textContent === "—" ? "板上比對未完成" : "板上比對完成";
      setNote(`電腦端 ${scores}/4 已出分 · ${board} · 本輪 ${duration(performance.now() - started)}`, scores < 4 || $("#board-score").textContent === "—");
    }
  } catch (error) {
    for (const id of ["input-link", "align-node", "fork", "enroll", "compare"]) {
      if ($("#" + id).dataset.flow === "active") flow(id);
    }
    $("#align-state").textContent = "本輪中止";
    setNote(error.name === "TimeoutError" ? "本機運算未及時完成，請重新確認設備與軟體環境。" : error.message, true);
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
    const picker = $("#device-port");
    const chosen = state.port || picker.value || state.config.default_port;
    picker.replaceChildren(...state.config.ports.map((port) => new Option(port, port)));
    if (state.config.ports.includes(chosen)) picker.value = chosen;
    if (!state.config.live) {
      boardState("樣本模式");
      setDeviceNote("目前以樣本模式啟動。接板時請用 Windows 啟動器選擇即時驗證。");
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
  }
}

$("#shoot").addEventListener("click", async () => {
  if (parts.length === 2) return run("live");
  if (!state.camera) {
    $("#shoot").disabled = true;
    return openCamera();
  }
  $("#shoot").disabled = true;
  try {
    await addPhoto(await makeJpeg(video, true));
  } catch (error) {
    $("#capture-help").textContent = error.message;
  } finally {
    updateButtons();
  }
});

$("#pick").addEventListener("click", () => $("#files").click());
$("#files").addEventListener("change", async (event) => {
  const files = [...event.target.files].slice(0, 2 - parts.length);
  const turn = state.cameraTurn;
  event.target.value = "";
  $("#pick").disabled = true;
  $("#shoot").disabled = true;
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
        await addPhoto(blob);
      } finally {
        URL.revokeObjectURL(url);
      }
    }
  } catch (error) {
    $("#capture-help").textContent = error.message;
  } finally {
    updateButtons();
  }
});
$("#reset").addEventListener("click", () => setMode(state.mode));
$("#run-sample").addEventListener("click", () => run("sample"));
$("#sample-mode").addEventListener("click", () => setMode("sample"));
$("#live-mode").addEventListener("click", () => setMode("live"));
$("#settings").addEventListener("click", () => { $("#device-dialog").showModal(); scan(); });
$("#scan").addEventListener("click", scan);
$("#connect").addEventListener("click", connect);
window.addEventListener("pagehide", clearPhotos);
scan().then(() => { if ($("#device-port").value && state.config?.default_port === $("#device-port").value) connect(); });
