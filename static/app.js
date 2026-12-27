const CLASS_COLORS = {
  plastic: "#ffa500",
  paper: "#32c8c8",
  metal: "#b4b4b4",
  glass: "#00ffff",
  organic: "#32cd32",
  "e-waste": "#ff4500",
};

const MAX_UPLOAD_BYTES = 10 * 1024 * 1024;
const ALLOWED_MIME_TYPES = new Set(["image/jpeg", "image/png", "image/webp"]);

const confSlider = document.getElementById("conf-slider");
const confValue = document.getElementById("conf-value");
const errorBanner = document.getElementById("error-banner");
const errorCodeEl = document.getElementById("error-code");
const errorMsgEl = document.getElementById("error-message");

document.getElementById("error-close").addEventListener("click", () => {
  errorBanner.classList.add("hidden");
});

function showError(code, message) {
  errorCodeEl.textContent = String(code || "ERROR");
  errorMsgEl.textContent = String(message || "An unexpected error occurred.");
  errorBanner.classList.remove("hidden");
}

function clearError() {
  errorBanner.classList.add("hidden");
}

function validateClientFile(file) {
  if (!file) return false;
  if (file.type && !ALLOWED_MIME_TYPES.has(file.type.toLowerCase())) {
    showError("UNSUPPORTED_MEDIA_TYPE", "Only JPEG, PNG, and WEBP images are allowed.");
    return false;
  }
  if (file.size > MAX_UPLOAD_BYTES) {
    showError("PAYLOAD_TOO_LARGE", "File exceeds the 10 MB upload limit.");
    return false;
  }
  return true;
}

confSlider.addEventListener("input", () => {
  confValue.textContent = Number(confSlider.value).toFixed(2);
});

// Tabs
document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
    document.querySelectorAll(".panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    const targetPanel = document.getElementById(`panel-${btn.dataset.tab}`);
    if (targetPanel) targetPanel.classList.add("active");
  });
});

// Health Check
async function checkHealth() {
  const healthPill = document.getElementById("health-pill");
  const backendPill = document.getElementById("backend-pill");
  try {
    const res = await fetch("/health");
    const data = await res.json();
    backendPill.textContent = `Backend: ${String(data.backend || "unknown")}`;
    if (data.model_loaded) {
      healthPill.textContent = "API Online (Model Ready)";
      healthPill.className = "pill pill-ok";
    } else {
      healthPill.textContent = "Degraded (Model Not Loaded)";
      healthPill.className = "pill pill-warn";
    }
  } catch {
    healthPill.textContent = "API Offline";
    healthPill.className = "pill pill-err";
  }
}
checkHealth();

// Single Image Prediction
const singleInput = document.getElementById("single-input");
const singleDropzone = document.getElementById("single-dropzone");
const singleRunBtn = document.getElementById("single-run-btn");
const singleCanvas = document.getElementById("single-canvas");
const singlePlaceholder = document.getElementById("single-placeholder");
let selectedFile = null;
let loadedImage = null;

function handleSingleFile(file) {
  clearError();
  if (!validateClientFile(file)) {
    selectedFile = null;
    singleRunBtn.disabled = true;
    return;
  }
  selectedFile = file;
  singleRunBtn.disabled = false;
  singleDropzone.querySelector(".dropzone-title").textContent = file.name;

  const reader = new FileReader();
  reader.onload = (e) => {
    const img = new Image();
    img.onload = () => {
      loadedImage = img;
      singleCanvas.width = img.width;
      singleCanvas.height = img.height;
      const ctx = singleCanvas.getContext("2d");
      ctx.drawImage(img, 0, 0);
      singlePlaceholder.classList.add("hidden");
    };
    img.src = e.target.result;
  };
  reader.readAsDataURL(file);
}

singleInput.addEventListener("change", (e) => handleSingleFile(e.target.files[0]));
singleDropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  singleDropzone.classList.add("dragover");
});
singleDropzone.addEventListener("dragleave", () => singleDropzone.classList.remove("dragover"));
singleDropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  singleDropzone.classList.remove("dragover");
  handleSingleFile(e.dataTransfer.files[0]);
});

singleRunBtn.addEventListener("click", async () => {
  if (!selectedFile) return;
  clearError();
  const formData = new FormData();
  formData.append("file", selectedFile);

  try {
    const res = await fetch(`/predict/image?conf_threshold=${encodeURIComponent(confSlider.value)}`, {
      method: "POST",
      body: formData,
    });
    const data = await res.json();
    if (!res.ok) {
      showError(data.error_code, data.message);
      return;
    }

    document.getElementById("single-count").textContent = String(data.total_detections);
    document.getElementById("single-latency").textContent = `${data.inference_time_ms} ms`;
    document.getElementById("single-fps").textContent = `${data.fps} FPS`;

    const ctx = singleCanvas.getContext("2d");
    if (loadedImage) {
      ctx.drawImage(loadedImage, 0, 0);
    }

    const tbody = document.getElementById("single-tbody");
    tbody.replaceChildren();
    data.detections.forEach((det) => {
      const [x1, y1, x2, y2] = det.bbox;
      const color = CLASS_COLORS[det.class_name] || "#38bdf8";
      ctx.strokeStyle = color;
      ctx.lineWidth = 3;
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

      const label = `${det.class_name} ${(det.confidence * 100).toFixed(0)}%`;
      ctx.font = "bold 14px sans-serif";
      ctx.fillStyle = color;
      ctx.fillText(label, x1, Math.max(18, y1 - 6));

      const tr = document.createElement("tr");

      const tdClass = document.createElement("td");
      const strongClass = document.createElement("strong");
      strongClass.textContent = String(det.class_name);
      tdClass.appendChild(strongClass);

      const tdConf = document.createElement("td");
      tdConf.textContent = `${(det.confidence * 100).toFixed(1)}%`;

      const tdBox = document.createElement("td");
      tdBox.textContent = `[${det.bbox.map((v) => Math.round(v)).join(", ")}]`;

      tr.append(tdClass, tdConf, tdBox);
      tbody.appendChild(tr);
    });
    document.getElementById("single-table-wrap").classList.remove("hidden");
  } catch (err) {
    showError("NETWORK_ERROR", err.message);
  }
});

// Batch Upload
const batchInput = document.getElementById("batch-input");
const batchRunBtn = document.getElementById("batch-run-btn");
let batchFiles = [];

batchInput.addEventListener("change", (e) => {
  clearError();
  const candidates = Array.from(e.target.files || []);
  const validFiles = candidates.filter(validateClientFile);
  batchFiles = validFiles.slice(0, 16);
  document.getElementById("batch-file-count").textContent =
    batchFiles.length > 0 ? `${batchFiles.length} valid file(s) selected` : "No files selected";
  batchRunBtn.disabled = batchFiles.length === 0;
});

batchRunBtn.addEventListener("click", async () => {
  if (!batchFiles.length) return;
  clearError();
  const formData = new FormData();
  batchFiles.forEach((f) => formData.append("files", f));

  try {
    const res = await fetch(`/predict/batch?conf_threshold=${encodeURIComponent(confSlider.value)}`, {
      method: "POST",
      body: formData,
    });
    const data = await res.json();
    if (!res.ok) {
      showError(data.error_code, data.message);
      return;
    }

    const countsGrid = document.getElementById("batch-counts-grid");
    countsGrid.replaceChildren();
    Object.entries(data.aggregated_counts).forEach(([cls, count]) => {
      const card = document.createElement("div");
      card.className = "count-card";

      const clsDiv = document.createElement("div");
      clsDiv.className = "cls";
      clsDiv.textContent = String(cls);

      const numDiv = document.createElement("div");
      numDiv.className = "num";
      numDiv.textContent = String(count);

      card.append(clsDiv, numDiv);
      countsGrid.appendChild(card);
    });

    const list = document.getElementById("batch-results-list");
    list.replaceChildren();
    data.results.forEach((r) => {
      const row = document.createElement("div");
      row.className = "batch-item";

      const nameSpan = document.createElement("span");
      const strongName = document.createElement("strong");
      strongName.textContent = String(r.filename);
      nameSpan.appendChild(strongName);

      const statsSpan = document.createElement("span");
      statsSpan.textContent = `${r.total_detections} detections (${r.inference_time_ms} ms)`;

      row.append(nameSpan, statsSpan);
      list.appendChild(row);
    });
    document.getElementById("batch-summary").classList.remove("hidden");
  } catch (err) {
    showError("NETWORK_ERROR", err.message);
  }
});

// Live Stream
const streamVideo = document.getElementById("stream-video");
const streamStartBtn = document.getElementById("stream-start-btn");
const streamStopBtn = document.getElementById("stream-stop-btn");
const streamAnnotated = document.getElementById("stream-annotated");
const streamPlaceholder = document.getElementById("stream-placeholder");
let mediaStream = null;
let streamActive = false;
const offscreenCanvas = document.createElement("canvas");

async function processStreamFrame() {
  if (!streamActive || !streamVideo.videoWidth) return;
  offscreenCanvas.width = streamVideo.videoWidth;
  offscreenCanvas.height = streamVideo.videoHeight;
  offscreenCanvas.getContext("2d").drawImage(streamVideo, 0, 0);
  const frameB64 = offscreenCanvas.toDataURL("image/jpeg", 0.8);

  try {
    const res = await fetch("/predict/stream-frame", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        frame_base64: frameB64,
        conf_threshold: Number(confSlider.value),
        return_annotated: true,
      }),
    });
    const data = await res.json();
    if (!res.ok) {
      showError(data.error_code, data.message);
    } else {
      document.getElementById("stream-count").textContent = String(data.total_detections);
      document.getElementById("stream-latency").textContent = `${data.inference_time_ms} ms`;
      document.getElementById("stream-fps").textContent = `${data.fps} FPS`;
      if (data.annotated_frame_base64) {
        streamAnnotated.src = `data:image/jpeg;base64,${data.annotated_frame_base64}`;
        streamAnnotated.classList.remove("hidden");
        streamPlaceholder.classList.add("hidden");
      }
    }
  } catch (err) {
    showError("STREAM_ERROR", err.message);
  }

  if (streamActive) {
    setTimeout(processStreamFrame, 120);
  }
}

streamStartBtn.addEventListener("click", async () => {
  clearError();
  try {
    mediaStream = await navigator.mediaDevices.getUserMedia({ video: true });
    streamVideo.srcObject = mediaStream;
    streamActive = true;
    streamStartBtn.disabled = true;
    streamStopBtn.disabled = false;
    streamVideo.onloadedmetadata = () => processStreamFrame();
  } catch (err) {
    showError("CAMERA_ERROR", `Could not access webcam: ${err.message}`);
  }
});

streamStopBtn.addEventListener("click", () => {
  streamActive = false;
  if (mediaStream) {
    mediaStream.getTracks().forEach((t) => t.stop());
    mediaStream = null;
  }
  streamStartBtn.disabled = false;
  streamStopBtn.disabled = true;
});
