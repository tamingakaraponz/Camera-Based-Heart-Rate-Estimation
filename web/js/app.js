// Web version: camera (or a test video) -> MediaPipe face landmarks -> forehead and cheek
// polygons -> skin pixels (S3+F2) -> mean skin colour per frame -> every second: POS, band-pass,
// FFT -> heart rate and signal quality.  Everything runs in this browser tab; no image ever
// leaves the computer.

// MediaPipe tasks-vision 1.3.0 (Apache-2.0) is served from this site, not a CDN: no third party sees visitors.
import { FaceLandmarker, FilesetResolver } from "../vendor/mediapipe/vision_bundle.mjs";
import { LandmarkSmoother, ROI_NAMES, polygonBox, roiPolygons, toPixelPoints } from "./roi.js";
import { lockCameraSettings, startCamera, stopCamera } from "./camera.js";
import { AviReader } from "./avi.js";
import { LiveEstimator } from "./estimator.js";
import { ChromaHairSkinDetector, REGION_NAMES, cropRegion, measureSkin } from "./skin.js";

const WASM_URL = new URL("../vendor/mediapipe/wasm", import.meta.url).href;
const MODEL_URL = new URL("../models/face_landmarker.task", import.meta.url).href;
const LOCK_AFTER_SECONDS = 3;
const CALIBRATION_SECONDS = 3;
const ROI_COLOURS = { forehead: "#ffb000", left_cheek: "#00c8ff", right_cheek: "#00c8ff" };

const video = document.getElementById("video");
const canvas = document.getElementById("canvas");
const context = canvas.getContext("2d", { willReadFrequently: true });
const tint = document.createElement("canvas");
const tintContext = tint.getContext("2d");
const statusText = document.getElementById("status");
const statsText = document.getElementById("stats");
const startButton = document.getElementById("start");
const fileInput = document.getElementById("file");
const stopButton = document.getElementById("stop");
const windowSelect = document.getElementById("window");
const bpmText = document.getElementById("bpm");
const qualityText = document.getElementById("quality");
const lightDot = document.getElementById("light");
const traceCanvas = document.getElementById("trace");
const traceContext = traceCanvas.getContext("2d");
const adviceText = document.getElementById("advice");
const exportButton = document.getElementById("export");
const clockText = document.getElementById("clock");
const clipButton = document.getElementById("clip");
const recordBox = document.getElementById("record");
const COMPRESSED_FILE_ADVICE = "ไฟล์นี้ถูกบีบอัด (.mp4/.webm) ซึ่งลบการเปลี่ยนสีเล็กๆ ของชีพจรทิ้ง ผลอาจคลาดเคลื่อนมาก แนะนำใช้กล้องสด หรือไฟล์ .avi ที่ไม่บีบอัด";
const LOW_LIGHT_ADVICE = "แสงน้อยเกินไป เพิ่มแสงที่ใบหน้า เช่น หันหน้าเข้าหาหน้าต่างหรือโคมไฟ";
let compressedSource = false;
const QUALITY_TEXT = {
  good: "สัญญาณดี",
  fair: "สัญญาณพอใช้ ค่าอาจคลาดเคลื่อน",
  poor: "สัญญาณไม่ดี อย่าเชื่อค่านี้",
  unknown: "รอข้อมูล",
};
const UNAVAILABLE_TEXT = {
  input_gap: "ภาพขาดช่วง กำลังรอข้อมูลต่อเนื่อง",
  insufficient_recent_support: "ข้อมูลล่าสุดไม่พอ ลองนั่งนิ่งๆ ให้เห็นหน้าเต็ม",
  motion: "ขยับอยู่ อยู่นิ่งๆ สักครู่ เดี๋ยวตัวเลขกลับมา",
};
const MOVING_TEXT = "ขยับอยู่ อยู่นิ่งๆ สักครู่";

let fileset = null;
let landmarker = null;
let stream = null;
let smoother = new LandmarkSmoother();
let skinDetector = new ChromaHairSkinDetector();
let estimator = new LiveEstimator({ windowSeconds: chosenWindow() });
let lastSampleTime = -Infinity;
let lastTimestampMs = -1;
let running = false;
let generation = 0; // bumped on every restart so callbacks of an old source stop
let cameraLockDone = false;
const timing = { frames: 0, since: performance.now(), detectMs: 0, skinMs: 0 };

// Log of the current run for the CSV download: one row per processed frame, with the
// once-a-second reading attached to the frame that produced it.  Kept only in this tab.
const LOG_LIMIT = 30 * 60 * 30; // about 30 minutes at 30 FPS
let log = [];
let logStart = null; // clock value of the first frame, so t_s starts at 0
let logStartedAt = null; // wall-clock time of the first frame (ISO), to line up with a screen recording

// Optional clip of what the program sees (the canvas: frame + regions + skin tint), recorded in this
// tab only.  It starts on the first logged frame, so clip time ~= t_s in the CSV.
const CLIP_MAX_SECONDS = 5 * 60;
let recorder = null;
let clipChunks = [];
let clipBlob = null;
let clipType = "";
let clipTimer = null;

function pickClipType() {
  if (typeof MediaRecorder === "undefined") return null;
  for (const type of ["video/mp4;codecs=avc1", "video/mp4", "video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm"]) {
    if (MediaRecorder.isTypeSupported?.(type)) return type;
  }
  return "";
}

function startClip() {
  const type = pickClipType();
  if (type === null || !canvas.captureStream) {
    setStatus("เบราว์เซอร์นี้อัดคลิปไม่ได้ แต่ยังดาวน์โหลด CSV ได้");
    return;
  }
  clipChunks = [];
  clipBlob = null;
  const rec = new MediaRecorder(canvas.captureStream(30), { ...(type ? { mimeType: type } : {}), videoBitsPerSecond: 1_000_000 });
  rec.ondataavailable = (event) => { if (event.data?.size && rec === recorder) clipChunks.push(event.data); };
  rec.onstop = () => {
    if (rec !== recorder) return;
    clipType = rec.mimeType || type || "video/webm";
    clipBlob = clipChunks.length ? new Blob(clipChunks, { type: clipType }) : null;
    clipChunks = [];
    recorder = null;
    clipButton.disabled = !clipBlob;
  };
  recorder = rec;
  rec.start(1000);
  clipTimer = setTimeout(() => stopClip(), CLIP_MAX_SECONDS * 1000);
}

/** keep=false throws the clip away (a new run started). */
function stopClip(keep = true) {
  clearTimeout(clipTimer);
  if (!recorder) return;
  if (!keep) {
    const old = recorder;
    recorder = null;
    clipChunks = [];
    if (old.state !== "inactive") old.stop();
    return;
  }
  if (recorder.state !== "inactive") recorder.stop();
}

function downloadClip() {
  if (!clipBlob) return;
  const ext = clipType.includes("mp4") ? "mp4" : "webm";
  saveBlob(clipBlob, `ippg_${(logStartedAt ?? new Date().toISOString()).replace(/[:.]/g, "-")}.${ext}`);
}

function saveBlob(blob, name) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  document.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

/** Analysis window picked on the page (seconds). Shorter = first number sooner but less accurate. */
function chosenWindow() {
  return Number(windowSelect?.value) || 8;
}

function waitText() {
  return `รอข้อมูล (ต้องใช้ราว ${CALIBRATION_SECONDS + chosenWindow()} วินาที)`;
}

function setStatus(message) {
  statusText.textContent = message;
}

async function createLandmarker() {
  if (landmarker) return landmarker;
  setStatus("กำลังโหลดโมเดลหาใบหน้า...");
  fileset ??= await FilesetResolver.forVisionTasks(WASM_URL);
  // Same settings as the Python tracker (IPPGConfig): one face, 0.5 confidences, VIDEO mode.
  landmarker = await FaceLandmarker.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: MODEL_URL, delegate: "CPU" },
    runningMode: "VIDEO",
    numFaces: 1,
    minFaceDetectionConfidence: 0.5,
    minFacePresenceConfidence: 0.5,
    minTrackingConfidence: 0.5,
    outputFaceBlendshapes: false,
    outputFacialTransformationMatrixes: false,
  });
  return landmarker;
}

/** One frame -> polygons (or null when no face). Timestamps must keep increasing. */
export function detectRegions(source, width, height, timestampMs) {
  const stamp = Math.max(Math.round(timestampMs), lastTimestampMs + 1);
  lastTimestampMs = stamp;
  const begun = performance.now();
  const result = landmarker.detectForVideo(source, stamp);
  timing.detectMs = performance.now() - begun;
  if (!result.faceLandmarks?.length) {
    smoother.reset();
    return null;
  }
  const smoothed = smoother.update(toPixelPoints(result.faceLandmarks[0], width, height));
  return roiPolygons(smoothed);
}

/** Cut the three regions out of the frame on the canvas and measure the skin colour. */
export function measureFrame(polygons, timeSeconds) {
  const begun = performance.now();
  const { data } = context.getImageData(0, 0, canvas.width, canvas.height);
  const regions = {};
  for (const name of REGION_NAMES) regions[name] = cropRegion(data, canvas.width, canvas.height, polygons[name]);
  const result = measureSkin(regions, skinDetector, timeSeconds);
  timing.skinMs = performance.now() - begun;
  return { ...result, regions };
}

/** Tint the pixels that count as skin (what the measurement really uses). */
function drawSkin(measurement) {
  if (!measurement.parts) return;
  REGION_NAMES.forEach((name, index) => {
    const region = measurement.regions[name];
    const { mask } = measurement.parts[index];
    const image = tintContext.createImageData(region.width, region.height);
    for (let i = 0; i < mask.length; i += 1) {
      if (mask[i]) image.data.set([0, 220, 120, 150], 4 * i);
    }
    tint.width = region.width;
    tint.height = region.height;
    tintContext.putImageData(image, 0, 0);
    context.drawImage(tint, region.box[0], region.box[1]);
  });
}

function drawFrame() {
  context.drawImage(video, 0, 0, canvas.width, canvas.height);
}

function draw(polygons, measurement = null) {
  if (!polygons) return;
  if (measurement) drawSkin(measurement);
  for (const name of ROI_NAMES) {
    const polygon = polygons[name];
    context.beginPath();
    polygon.forEach(([x, y], index) => (index ? context.lineTo(x, y) : context.moveTo(x, y)));
    context.closePath();
    context.fillStyle = `${ROI_COLOURS[name]}33`;
    context.strokeStyle = ROI_COLOURS[name];
    context.lineWidth = 2;
    context.fill();
    context.stroke();
  }
}

/** Total skin pixels of the three regions (null when not measured); a jump means movement. */
function skinPixelCount(measurement) {
  return measurement?.rgb && measurement.parts ? measurement.parts.reduce((sum, part) => sum + part.count, 0) : null;
}

/** Feed one frame to the estimator; draw a new reading when one is due (about once a second). */
function feedEstimator(timeSeconds, rgb, skinPixels = null) {
  if (!(timeSeconds > lastSampleTime)) return; // a player can report the same frame twice
  lastSampleTime = timeSeconds;
  const reading = estimator.push(timeSeconds, rgb, skinPixels);
  if (reading) showReading(reading);
  return reading;
}

/** Advice under the buttons: compressed file (for the whole run) and/or too dark (per reading). */
function showAdvice(lowLight = false) {
  const lines = [];
  if (compressedSource) lines.push(COMPRESSED_FILE_ADVICE);
  if (lowLight) lines.push(LOW_LIGHT_ADVICE);
  adviceText.textContent = lines.join(" · ");
  adviceText.hidden = lines.length === 0;
}

function showReading(reading) {
  const estimated = reading.status === "estimated";
  bpmText.textContent = estimated && !reading.hidden ? String(Math.round(reading.displayBpm ?? reading.bpm)) : "--";
  lightDot.className = `light ${reading.quality}`;
  showAdvice(estimated && reading.lowLight);
  qualityText.textContent = reading.moving
    ? MOVING_TEXT
    : estimated && reading.hidden
    ? `สัญญาณไม่ดี${reading.lowLight ? "เพราะแสงน้อย" : ""} กำลังวัดใหม่ อยู่นิ่งๆ ในที่สว่าง (SNR ${reading.snrDb.toFixed(1)} dB)`
    : estimated
    ? `${QUALITY_TEXT[reading.quality]} (SNR ${reading.snrDb.toFixed(1)} dB)`
    : reading.status === "collecting" ? `กำลังเก็บข้อมูล ${estimator.windowSeconds} วินาทีแรก` : (UNAVAILABLE_TEXT[reading.reason] ?? "ยังวัดไม่ได้");
  drawTrace(estimated ? reading.pulse : null);
}

function drawTrace(pulse) {
  const { width, height } = traceCanvas;
  traceContext.clearRect(0, 0, width, height);
  if (!pulse) return;
  const recent = pulse.slice(-150); // last 5 s at 30 FPS
  const low = Math.min(...recent);
  const span = Math.max(...recent) - low || 1;
  traceContext.beginPath();
  recent.forEach((value, i) => {
    const x = (i / (recent.length - 1)) * width;
    const y = height - 8 - ((value - low) / span) * (height - 16);
    if (i) traceContext.lineTo(x, y);
    else traceContext.moveTo(x, y);
  });
  traceContext.strokeStyle = "#d6336c";
  traceContext.lineWidth = 2;
  traceContext.stroke();
}

function updateStats() {
  timing.frames += 1;
  const elapsed = (performance.now() - timing.since) / 1000;
  if (elapsed >= 1) {
    statsText.textContent = `${(timing.frames / elapsed).toFixed(1)} fps · หาใบหน้า ${timing.detectMs.toFixed(1)} ms · เลือกผิว ${timing.skinMs.toFixed(1)} ms ต่อเฟรม · ${canvas.width}×${canvas.height}`;
    timing.frames = 0;
    timing.since = performance.now();
  }
}

function logFrame(clock, status, measurement, reading) {
  if (logStart === null) {
    logStart = clock;
    logStartedAt = new Date().toISOString();
    if (recordBox.checked) startClip();
  }
  const t = clock - logStart;
  clockText.textContent = `t = ${t.toFixed(1)} s`;
  if (log.length >= LOG_LIMIT) return;
  log.push({ t, status, rgb: measurement?.rgb ?? null, counts: measurement?.parts?.map((part) => part.count) ?? null,
             detectMs: timing.detectMs, reading: reading ?? null });
  exportButton.disabled = false;
}

const CSV_HEADER = ["t_s", "frame_status", "r", "g", "b", "n_forehead", "n_left_cheek", "n_right_cheek", "detect_ms",
  "reading_status", "reason", "bpm_raw", "bpm_shown", "snr_db", "quality", "hidden", "skin_luma", "low_light"];

function csvCell(value, digits) {
  if (value === null || value === undefined || (typeof value === "number" && !Number.isFinite(value))) return "";
  if (typeof value === "number") return digits === undefined ? String(value) : value.toFixed(digits);
  const text = String(value);
  return /[",\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
}

function buildCsv() {
  const lines = [
    `# iPPG web log; started ${logStartedAt}; window ${estimator.windowSeconds} s; clip ${recordBox.checked ? "recorded from t_s=0" : "off"}; ${navigator.userAgent.replace(/[\r\n]/g, " ")}`,
    CSV_HEADER.join(","),
  ];
  for (const row of log) {
    const r = row.reading;
    const shown = r && r.status === "estimated" && !r.hidden ? r.displayBpm : null;
    lines.push([
      csvCell(row.t, 4), csvCell(row.status),
      csvCell(row.rgb?.[0], 4), csvCell(row.rgb?.[1], 4), csvCell(row.rgb?.[2], 4),
      csvCell(row.counts?.[0]), csvCell(row.counts?.[1]), csvCell(row.counts?.[2]), csvCell(row.detectMs, 1),
      csvCell(r?.status), csvCell(r?.reason), csvCell(r?.bpm, 2), csvCell(shown, 2), csvCell(r?.snrDb, 2),
      csvCell(r?.quality), csvCell(r ? (r.hidden ? 1 : 0) : null), csvCell(r?.skinLuma, 2), csvCell(r ? (r.lowLight ? 1 : 0) : null),
    ].join(","));
  }
  return lines.join("\n") + "\n";
}

function downloadCsv() {
  if (!log.length) return;
  saveBlob(new Blob([buildCsv()], { type: "text/csv" }), `ippg_${(logStartedAt ?? new Date().toISOString()).replace(/[:.]/g, "-")}.csv`);
}

/** Everything done for one picture that is already on the canvas: face, skin, estimator, drawing. */
function processFrame(source, clock, timestampMs) {
  const polygons = detectRegions(source, canvas.width, canvas.height, timestampMs);
  let measurement = null;
  if (polygons) {
    measurement = measureFrame(polygons, clock);
    setStatus(measurement.status === "calibrating"
      ? `${measurement.message} ${Math.round(100 * skinDetector.progress(clock))}%`
      : measurement.message);
  } else {
    setStatus("ไม่เจอใบหน้า มองกล้องตรงๆ");
  }
  const reading = feedEstimator(clock, measurement?.rgb ?? null, skinPixelCount(measurement));
  logFrame(clock, polygons ? measurement.status : "face_missing", measurement, reading);
  draw(polygons, measurement);
  updateStats();
  return { polygons, measurement };
}

function onFrame(now, metadata, runId) {
  if (!running || runId !== generation) return;
  const fromFile = !stream;
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  drawFrame();
  processFrame(video, fromFile ? metadata.mediaTime : now / 1000, fromFile ? metadata.mediaTime * 1000 : now);
  if (!fromFile && !cameraLockDone && metadata.mediaTime >= LOCK_AFTER_SECONDS) {
    cameraLockDone = true;
    lockCameraSettings(stream.getVideoTracks()[0])
      .then((locked) => console.info("camera locked:", locked))
      .catch((error) => console.warn("camera lock failed:", error));
  }
  video.requestVideoFrameCallback((n, m) => onFrame(n, m, runId));
}

// A fresh landmarker per run, like Python's new tracker per video: MediaPipe remembers
// the last timestamp internally and refuses a new source whose clock starts at 0 again.
function resetTracking() {
  generation += 1;
  landmarker?.close();
  landmarker = null;
  smoother = new LandmarkSmoother();
  skinDetector = new ChromaHairSkinDetector();
  estimator = new LiveEstimator({ windowSeconds: chosenWindow() });
  lastSampleTime = -Infinity;
  bpmText.textContent = "--";
  lightDot.className = "light unknown";
  qualityText.textContent = waitText();
  drawTrace(null);
  showAdvice(false);
  lastTimestampMs = -1;
  cameraLockDone = false;
  log = [];
  logStart = null;
  logStartedAt = null;
  clockText.textContent = "t = 0.0 s";
  exportButton.disabled = true;
  stopClip(false);
  clipBlob = null;
  clipButton.disabled = true;
}

async function run(startSource) {
  running = false;
  stopCamera(stream);
  stream = null;
  resetTracking();
  try {
    await createLandmarker();
    stream = await startSource();
    running = true;
    document.body.classList.add("live");
    document.body.classList.toggle("mirrored", Boolean(stream));
    setStatus("กำลังหาใบหน้า...");
    const runId = generation;
    video.requestVideoFrameCallback((n, m) => onFrame(n, m, runId));
  } catch (error) {
    console.error(error);
    setStatus(explainStartError(error));
  }
}

/**
 * An uncompressed .avi (the research dataset format) cannot be played by a browser, so its frames
 * are read one by one and run through exactly the same steps as camera frames.  Time comes from
 * the frame number, so the speed of this computer does not change the result.
 */
async function runAvi(file) {
  running = false;
  stopCamera(stream);
  stream = null;
  video.pause();
  resetTracking();
  try {
    await createLandmarker();
    setStatus("กำลังอ่านไฟล์ AVI...");
    const reader = await AviReader.open(file);
    const runId = generation;
    canvas.width = reader.width;
    canvas.height = reader.height;
    running = true;
    document.body.classList.add("live");
    document.body.classList.remove("mirrored");
    for (let k = 0; k < reader.frameCount; k += 1) {
      if (!running || runId !== generation) return;
      const rgba = await reader.readRgba(k);
      context.putImageData(new ImageData(rgba, reader.width, reader.height), 0, 0);
      const t = (k + 1) / reader.fps;
      processFrame(canvas, t, t * 1000);
      await new Promise((resolve) => setTimeout(resolve, 0)); // let the page repaint and the Stop button work
    }
    running = false;
    setStatus(`ประมวลผลไฟล์ครบ ${reader.frameCount} เฟรมแล้ว`);
  } catch (error) {
    console.error(error);
    running = false;
    setStatus(error?.name === "AviError" || error?.constructor?.name === "AviError" ? error.message : explainStartError(error));
  }
}

function explainStartError(error) {
  if (error?.name === "NotAllowedError") return "ไม่ได้รับอนุญาตให้ใช้กล้อง กดอนุญาตที่แถบที่อยู่ของเบราว์เซอร์ แล้วลองใหม่";
  if (error?.name === "NotFoundError") return "ไม่พบกล้องในเครื่องนี้";
  if (error?.name === "NotReadableError") return "กล้องถูกโปรแกรมอื่นใช้อยู่ ปิดโปรแกรมนั้นแล้วลองใหม่";
  return `เริ่มไม่ได้: ${error?.message ?? error}`;
}

async function playUrl(url) {
  video.srcObject = null;
  video.src = url;
  video.muted = true;
  video.loop = false;
  await video.play();
  return null;
}

startButton.addEventListener("click", () => {
  compressedSource = false;
  run(async () => (await startCamera(video)).stream);
});
stopButton.addEventListener("click", () => {
  running = false;
  generation += 1;
  stopCamera(stream);
  stream = null;
  video.pause();
  stopClip();
  document.body.classList.remove("live");
  setStatus("หยุดแล้ว กล้องปิดแล้ว");
});
clipButton.addEventListener("click", downloadClip);
exportButton.addEventListener("click", downloadCsv);
fileInput.addEventListener("change", () => {
  const file = fileInput.files?.[0];
  if (!file) return;
  if (/\.avi$/i.test(file.name)) {
    compressedSource = false;
    runAvi(file);
  } else {
    compressedSource = true;
    run(() => playUrl(URL.createObjectURL(file)));
  }
});
// Changing the window while something runs would mix two window lengths: start again instead.
windowSelect?.addEventListener("change", () => {
  if (running) {
    running = false;
    generation += 1;
    document.body.classList.remove("live");
    setStatus("เปลี่ยนความยาวช่วงวัดแล้ว กดเริ่มใหม่หรือเลือกไฟล์อีกครั้ง");
  }
  resetTracking();
});

// Local testing only (localhost): ?video=/path/on/this/server.webm plays a same-origin file.
const isLocal = ["localhost", "127.0.0.1", "[::1]"].includes(location.hostname);
const testVideo = new URLSearchParams(location.search).get("video");
if (isLocal && testVideo && testVideo.startsWith("/") && !testVideo.startsWith("//")) {
  run(() => playUrl(testVideo));
}

/**
 * Debug helper (used to compare with Python): play a same-origin video slowly and process every
 * decoded frame through the same code as the live page.  Frames are identified by the player's
 * presentation time (mediaTime * fps), so a skipped frame shows up as a hole instead of a shift.
 * Seeking (currentTime = ...) is NOT used: it can land on the nearest keyframe and return
 * the same picture again and again.
 */
async function playVideo(url, fps, maxFrames, rate = 0.5) {
  running = false;
  stopCamera(stream);
  stream = null;
  resetTracking();
  await createLandmarker();
  const runId = generation;
  video.srcObject = null;
  video.src = url;
  video.muted = true;
  video.playbackRate = rate;
  await new Promise((resolve) => video.addEventListener("loadeddata", resolve, { once: true }));
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  const frames = new Array(maxFrames).fill(null);
  let seen = 0;
  let duplicates = 0;
  await new Promise((resolve) => {
    const onVideoFrame = (now, metadata) => {
      if (runId !== generation) return resolve();
      const k = Math.round(metadata.mediaTime * fps);
      if (k >= maxFrames) return resolve();
      if (frames[k]) duplicates += 1;
      drawFrame();
      const polygons = detectRegions(video, canvas.width, canvas.height, metadata.mediaTime * 1000);
      const measurement = polygons ? measureFrame(polygons, (k + 1) / fps) : null;
      feedEstimator((k + 1) / fps, measurement?.rgb ?? null, skinPixelCount(measurement));
      draw(polygons, measurement);
      frames[k] = { polygons, status: measurement ? measurement.status : "face_missing", rgb: measurement?.rgb ?? null,
                    counts: measurement?.parts?.map((part) => part.count) ?? null };
      seen += 1;
      video.requestVideoFrameCallback(onVideoFrame);
    };
    video.addEventListener("ended", () => resolve(), { once: true });
    video.requestVideoFrameCallback(onVideoFrame);
    video.play();
  });
  video.pause();
  return { frames, seen, duplicates, missing: frames.filter((f) => f === null).length };
}

async function openUrlAvi(url) {
  const head = await fetch(url, { method: "HEAD" });
  if (!head.ok) throw new Error(`HEAD ${url} failed: ${head.status}`);
  const size = Number(head.headers.get("content-length"));
  const blob = {
    size,
    slice(a, b) {
      return {
        arrayBuffer: () => fetch(url, { headers: { Range: `bytes=${a}-${b - 1}` } }).then((r) => {
          if (!r.ok) throw new Error(`Range ${a}-${b - 1} failed: ${r.status}`);
          return r.arrayBuffer();
        }),
      };
    },
  };
  return AviReader.open(blob);
}

async function runAviBatch(url, { subject, maxFrames } = {}) {
  running = false;
  stopCamera(stream);
  stream = null;
  video.pause();
  resetTracking();
  await createLandmarker();
  const reader = await openUrlAvi(url);
  const total = maxFrames ? Math.min(maxFrames, reader.frameCount) : reader.frameCount;
  canvas.width = reader.width;
  canvas.height = reader.height;
  document.body.classList.add("live");
  document.body.classList.remove("mirrored");
  const frames = [];
  const countsByStatus = {};
  const t0 = performance.now();
  window.ippgDebug.batchProgress = { subject, done: 0, total };
  for (let k = 0; k < total; k += 1) {
    const rgba = await reader.readRgba(k);
    context.putImageData(new ImageData(rgba, reader.width, reader.height), 0, 0);
    const t = (k + 1) / reader.fps;
    const { polygons, measurement } = processFrame(canvas, t, t * 1000);
    const status = polygons ? measurement.status : "face_missing";
    countsByStatus[status] = (countsByStatus[status] ?? 0) + 1;
    frames.push({
      k,
      t,
      status,
      rgb: measurement?.rgb ? Array.from(measurement.rgb) : null,
      counts: measurement?.parts ? measurement.parts.map((part) => part.count) : null,
    });
    window.ippgDebug.batchProgress = { subject, done: k + 1, total };
  }
  const elapsedMs = performance.now() - t0;
  const payload = { subject, fps: reader.fps, frameCount: total, frames, elapsedMs };
  const res = await fetch(`/a1/result/${subject}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(`POST /a1/result/${subject} failed: ${res.status}`);
  return { subject, frameCount: total, countsByStatus, elapsedMs };
}

async function snapshotAviFrame(url, k, name) {
  await createLandmarker();
  const reader = await openUrlAvi(url);
  canvas.width = reader.width;
  canvas.height = reader.height;
  const rgba = await reader.readRgba(k);
  context.putImageData(new ImageData(rgba, reader.width, reader.height), 0, 0);
  const t = (k + 1) / reader.fps;
  const polygons = detectRegions(canvas, canvas.width, canvas.height, t * 1000);
  const measurement = polygons ? measureFrame(polygons, t) : null;
  draw(polygons, measurement);
  const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/png"));
  const res = await fetch(`/a1/snapshot/${name}.png`, { method: "POST", body: blob });
  if (!res.ok) throw new Error(`POST /a1/snapshot/${name}.png failed: ${res.status}`);
  return { k, name, status: polygons ? measurement.status : "face_missing" };
}

window.ippgDebug = {
  runAvi,
  runAviBatch,
  snapshotAviFrame,
  playVideo,
  polygonBox,
  getReference: () => skinDetector.reference,
  getEstimator: () => estimator,
  batchProgress: null,
};
setStatus("กด \"เริ่มใช้กล้อง\" หรือเลือกไฟล์วิดีโอ");
