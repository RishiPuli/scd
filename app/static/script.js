/* ═══════════════════════════════════════════════════════════
   SCD Detect — script.js
   Handles: drag-drop, file selection, preview, API call,
            animated result rendering, error handling
   ═══════════════════════════════════════════════════════════ */

"use strict";

// ── DOM refs ────────────────────────────────────────────────
const dropzone        = document.getElementById("dropzone");
const fileInput       = document.getElementById("file-input");
const previewArea     = document.getElementById("preview-area");
const previewImg      = document.getElementById("preview-img");
const resultOverlay   = document.getElementById("result-overlay");
const overlayBadge    = document.getElementById("overlay-badge");
const fileMeta        = document.getElementById("file-meta");
const clearBtn        = document.getElementById("clear-btn");
const analyzeBtn      = document.getElementById("analyze-btn");
const btnText         = document.getElementById("btn-text");
const btnSpinner      = document.getElementById("btn-spinner");

// Results
const placeholderCard  = document.getElementById("placeholder-card");
const predictionCard   = document.getElementById("prediction-card");
const metricsCard      = document.getElementById("metrics-card");
const explanationCard  = document.getElementById("explanation-card");
const tryAnotherBtn    = document.getElementById("try-another-btn");

const predIcon    = document.getElementById("pred-icon");
const predLabel   = document.getElementById("prediction-label");
const predType    = document.getElementById("prediction-type");
const confVal     = document.getElementById("conf-val");
const confBar     = document.getElementById("conf-bar");
const probVal     = document.getElementById("prob-val");
const metricsGrid = document.getElementById("metrics-grid");
const explText    = document.getElementById("explanation-text");

// State
let selectedFile = null;

/* ═══════════════ DRAG & DROP ═══════════════════════════════ */

["dragenter","dragover"].forEach(evt =>
  dropzone.addEventListener(evt, e => {
    e.preventDefault();
    dropzone.classList.add("drag-over");
  })
);

["dragleave","drop"].forEach(evt =>
  dropzone.addEventListener(evt, e => {
    e.preventDefault();
    dropzone.classList.remove("drag-over");
  })
);

dropzone.addEventListener("drop", e => {
  const file = e.dataTransfer?.files?.[0];
  if (file) handleFile(file);
});

dropzone.addEventListener("click", () => fileInput.click());
dropzone.addEventListener("keydown", e => {
  if (e.key === "Enter" || e.key === " ") fileInput.click();
});

fileInput.addEventListener("change", () => {
  if (fileInput.files?.[0]) handleFile(fileInput.files[0]);
});

/* ═══════════════ FILE HANDLING ═════════════════════════════ */

const ALLOWED_TYPES = ["image/jpeg","image/png","image/bmp",
                       "image/tiff","image/webp","image/gif"];
const MAX_SIZE_MB   = 20;

function handleFile(file) {
  if (!ALLOWED_TYPES.includes(file.type) && !file.name.match(/\.(jpe?g|png|bmp|tiff?|webp)$/i)) {
    showToast("Unsupported file type. Please upload a JPG, PNG, BMP, or TIFF image.", "error");
    return;
  }
  if (file.size > MAX_SIZE_MB * 1024 * 1024) {
    showToast(`File too large (${(file.size/1e6).toFixed(1)} MB). Maximum is ${MAX_SIZE_MB} MB.`, "error");
    return;
  }

  selectedFile = file;
  resetResults();

  // Show preview
  const reader = new FileReader();
  reader.onload = e => {
    previewImg.src = e.target.result;
    const sizeStr  = file.size > 1e6
      ? `${(file.size/1e6).toFixed(2)} MB`
      : `${(file.size/1024).toFixed(1)} KB`;
    fileMeta.textContent = `${file.name}  ·  ${sizeStr}  ·  ${file.type || "image"}`;
  };
  reader.readAsDataURL(file);

  dropzone.classList.add("hidden");
  previewArea.classList.remove("hidden");
  analyzeBtn.disabled = false;
}

clearBtn.addEventListener("click", () => {
  selectedFile = null;
  fileInput.value = "";
  previewImg.src  = "";
  previewArea.classList.add("hidden");
  dropzone.classList.remove("hidden");
  analyzeBtn.disabled = true;
  resetResults();
});

/* ═══════════════ ANALYSE ═══════════════════════════════════ */

analyzeBtn.addEventListener("click", async () => {
  if (!selectedFile) return;
  setLoading(true);
  resetResults(false);

  const formData = new FormData();
  formData.append("file", selectedFile);

  try {
    const res = await fetch("/predict", { method: "POST", body: formData });
    const data = await res.json();

    if (!res.ok) {
      throw new Error(data.error || `Server returned ${res.status}`);
    }

    renderResults(data);
  } catch (err) {
    console.error(err);
    showToast("⚠️  " + (err.message || "Could not reach the server."), "error");
    setLoading(false);
  }
});

/* ═══════════════ RENDER RESULTS ════════════════════════════ */

function renderResults(data) {
  setLoading(false);

  const isSickle = data.prediction === "Sickle";

  // ── Image overlay ──────────────────────────────────────────
  resultOverlay.className = "preview-overlay " + (isSickle ? "sickle" : "normal");
  overlayBadge.textContent = isSickle ? "🔴 Sickle" : "🟢 Normal";
  resultOverlay.classList.remove("hidden");

  // ── Prediction card ────────────────────────────────────────
  placeholderCard.classList.add("hidden");
  predictionCard.classList.remove("hidden");
  predictionCard.className = "card result-card " + (isSickle ? "state-sickle" : "state-normal");

  predIcon.textContent  = isSickle ? "🔴" : "🟢";
  predLabel.textContent = data.prediction;
  predType.textContent  = isSickle ? "Sickle Cell Detected" : "Normal Morphology";

  confVal.textContent = data.confidence.toFixed(1) + "%";

  // Animate bar after brief delay
  setTimeout(() => {
    confBar.style.width = data.confidence + "%";
  }, 60);

  probVal.textContent = data.probability.toFixed(6);

  // ── Metrics card ───────────────────────────────────────────
  metricsGrid.innerHTML = "";
  const metricDefs = [
    { key: "accuracy",  label: "Accuracy"  },
    { key: "auc",       label: "AUC"       },
    { key: "precision", label: "Precision" },
    { key: "recall",    label: "Recall"    },
    { key: "f1_score",  label: "F1 Score"  },
  ];

  metricDefs.forEach((def, i) => {
    const val = data.metrics[def.key];
    const pct = (val * 100).toFixed(2);
    const div = document.createElement("div");
    div.className = "metric-item";
    div.style.animationDelay = (i * 70) + "ms";
    div.innerHTML = `
      <div class="metric-label">${def.label}</div>
      <div class="metric-value">${pct}%</div>
      <div class="metric-bar-track">
        <div class="metric-bar-fill" data-width="${pct}" style="width:0%"></div>
      </div>`;
    metricsGrid.appendChild(div);
  });

  metricsCard.classList.remove("hidden");

  // Animate metric bars with stagger
  setTimeout(() => {
    document.querySelectorAll(".metric-bar-fill").forEach(bar => {
      bar.style.width = bar.dataset.width + "%";
    });
  }, 150);

  // ── Explanation card ───────────────────────────────────────
  explText.textContent = data.explanation;
  explanationCard.classList.remove("hidden");

  // ── Try another btn ────────────────────────────────────────
  tryAnotherBtn.classList.remove("hidden");

  // Scroll to results on mobile
  if (window.innerWidth < 900) {
    predictionCard.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  showToast(
    isSickle
      ? "🔴 Sickle Cell morphology detected."
      : "🟢 Normal RBC morphology detected.",
    "success"
  );
}

/* ═══════════════ TRY ANOTHER ══════════════════════════════ */

tryAnotherBtn.addEventListener("click", () => {
  selectedFile = null;
  fileInput.value = "";
  previewImg.src  = "";
  previewArea.classList.add("hidden");
  dropzone.classList.remove("hidden");
  analyzeBtn.disabled = true;
  resetResults();
  window.scrollTo({ top: 0, behavior: "smooth" });
});

/* ═══════════════ HELPERS ═══════════════════════════════════ */

function setLoading(on) {
  analyzeBtn.disabled = on;

  if (on) {
    btnText.textContent = "Analysing…";
    btnSpinner.classList.remove("hidden");

    // Full-page overlay
    const overlay = document.createElement("div");
    overlay.id = "loading-overlay";
    overlay.className = "loading-overlay";
    overlay.innerHTML = `
      <div class="loading-spinner-wrap">
        <div class="loading-ring"></div>
        <div class="loading-ring-inner"></div>
      </div>
      <p class="loading-text">Running AI Analysis</p>
      <p class="loading-sub">8× Test-Time Augmentation in progress…</p>`;
    document.body.appendChild(overlay);
  } else {
    btnText.textContent = "Analyse Image";
    btnSpinner.classList.add("hidden");
    const overlay = document.getElementById("loading-overlay");
    if (overlay) overlay.remove();
    analyzeBtn.disabled = !selectedFile;
  }
}

function resetResults(showPlaceholder = true) {
  predictionCard.classList.add("hidden");
  metricsCard.classList.add("hidden");
  explanationCard.classList.add("hidden");
  tryAnotherBtn.classList.add("hidden");
  resultOverlay.classList.add("hidden");
  confBar.style.width = "0%";
  predictionCard.className = "card result-card";

  if (showPlaceholder) {
    placeholderCard.classList.remove("hidden");
  } else {
    placeholderCard.classList.add("hidden");
  }
}

function showToast(msg, type = "success") {
  const existing = document.querySelector(".toast");
  if (existing) existing.remove();

  const toast = document.createElement("div");
  toast.className = `toast ${type}`;
  toast.textContent = msg;
  document.body.appendChild(toast);

  setTimeout(() => {
    toast.style.transition = "opacity .4s, transform .4s";
    toast.style.opacity    = "0";
    toast.style.transform  = "translateY(12px)";
    setTimeout(() => toast.remove(), 420);
  }, 4000);
}
