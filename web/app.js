// Pinned to a commit of Vorwes/vit-pet-classifier so the cached copy can
// never go stale. `?weights=<url>` overrides it (handy for local testing).
const MODEL_REVISION = "33a8b43a17930b1c024fe37d77014c1bf085d6f9";
const DEFAULT_WEIGHTS_URL =
  `https://huggingface.co/Vorwes/vit-pet-classifier/resolve/${MODEL_REVISION}/model.safetensors`;
const weightsUrl = new URLSearchParams(location.search).get("weights") || DEFAULT_WEIGHTS_URL;

const $ = (id) => document.getElementById(id);
const statusBox = document.querySelector(".model-status");
const meter = statusBox.querySelector(".meter");
const meterFill = $("meter-fill");
const statusText = $("status-text");
const dropzone = $("dropzone");
const fileInput = $("file-input");
const preview = $("preview");
const guessState = $("guess-state");
const results = $("results");
const timing = $("timing");
const working = $("working");
const elapsed = $("elapsed");
const exampleButtons = [...document.querySelectorAll(".example-list button")];

let modelReady = false;
let modelFailed = false;
let queued = null;
let latestId = 0; // only the newest request's result is shown
let previewUrl = null;
let loadingFromCache = false;

const mb = (n) => (n / 1e6).toFixed(0);
const seconds = (ms) => (ms / 1000).toFixed(ms < 10_000 ? 1 : 0);
const prettyLabel = (label) =>
  label.split("_").map((w) => w[0].toUpperCase() + w.slice(1)).join(" ");

function setStatus(state, text, percent) {
  statusBox.dataset.state = state;
  statusText.textContent = text;
  if (percent == null) {
    meter.removeAttribute("aria-valuenow");
    meterFill.style.width = "";
  } else {
    meter.setAttribute("aria-valuenow", String(Math.round(percent)));
    meterFill.style.width = `${percent}%`;
  }
}

function setGuessState(text, tone) {
  guessState.textContent = text;
  guessState.hidden = !text;
  if (tone) guessState.dataset.tone = tone; else delete guessState.dataset.tone;
}

// A single predict() call can't report partial progress, so show elapsed time.
let workingTimer = null;
function startWorking(label) {
  const t0 = performance.now();
  stopWorking();
  working.hidden = false;
  const tick = () => { elapsed.textContent = `${label} ${seconds(performance.now() - t0)} s`; };
  tick();
  workingTimer = setInterval(tick, 100);
}
function stopWorking() {
  clearInterval(workingTimer);
  workingTimer = null;
  working.hidden = true;
}

function renderResults(top) {
  results.replaceChildren(...top.map(({ label, probability }) => {
    const li = document.createElement("li");
    li.className = "result";
    const pct = probability * 100;
    li.innerHTML = `
      <span class="result-name"></span>
      <span class="result-prob">${pct < 0.1 ? "<0.1" : pct.toFixed(1)}%</span>
      <span class="result-bar" aria-hidden="true"><span style="width:${Math.max(pct, 0.5)}%"></span></span>`;
    li.querySelector(".result-name").textContent = prettyLabel(label);
    return li;
  }));
}

function run(id, bytes) {
  timing.textContent = "";
  if (modelFailed) {
    setGuessState("No guesses until the model loads.", "error");
    return;
  }
  results.dataset.busy = "true";
  if (!modelReady) {
    queued = { id, bytes };
    setGuessState("Your photo will be checked as soon as the model is ready.");
    startWorking("Waiting for the model:");
    return;
  }
  setGuessState("Looking at your photo…");
  startWorking("Running the model:");
  worker.postMessage({ type: "predict", id, bytes }, [bytes]);
}

// The request id is taken before any await, so whichever image the user
// picked last wins even if an earlier one finishes loading later.
async function useImage(getBlob, pressedButton) {
  const id = ++latestId;
  let blob, bytes;
  try {
    blob = await getBlob();
    if (id !== latestId) return;
    bytes = await blob.arrayBuffer();
  } catch (e) {
    if (id !== latestId) return;
    stopWorking();
    results.dataset.busy = "false";
    setGuessState(`${e.message} Try another example or use your own photo.`, "error");
    return;
  }
  if (id !== latestId) return;
  exampleButtons.forEach((b) => b.setAttribute("aria-pressed", String(b === pressedButton)));
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = URL.createObjectURL(blob);
  preview.src = previewUrl;
  preview.alt = pressedButton ? pressedButton.querySelector("img").alt : "Your photo";
  preview.hidden = false;
  dropzone.dataset.state = "filled";
  run(id, bytes);
}

async function fetchExample(button) {
  let res;
  try {
    res = await fetch(button.dataset.src);
  } catch {
    throw new Error("Couldn't load that example: check your connection.");
  }
  if (!res.ok) throw new Error(`Couldn't load that example (HTTP ${res.status}).`);
  return res.blob();
}

fileInput.addEventListener("change", () => {
  const file = fileInput.files?.[0];
  if (file) useImage(() => file, null);
  fileInput.value = ""; // allow picking the same file again
});

for (const type of ["dragenter", "dragover"]) {
  dropzone.addEventListener(type, (e) => {
    e.preventDefault();
    dropzone.dataset.drag = "over";
  });
}
for (const type of ["dragleave", "drop"]) {
  dropzone.addEventListener(type, () => delete dropzone.dataset.drag);
}
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  const file = [...(e.dataTransfer?.files ?? [])].find((f) => f.type.startsWith("image/"))
    ?? e.dataTransfer?.files?.[0];
  if (file) useImage(() => file, null);
});
// Dropping outside the zone shouldn't navigate away from the page.
window.addEventListener("dragover", (e) => e.preventDefault());
window.addEventListener("drop", (e) => e.preventDefault());

for (const button of exampleButtons) {
  button.addEventListener("click", () => useImage(() => fetchExample(button), button));
}

function failQueued(message) {
  if (!queued) return;
  queued = null;
  stopWorking();
  results.dataset.busy = "false";
  setGuessState(message, "error");
}

function onWorkerMessage({ data }) {
  switch (data.type) {
    case "status":
      if (data.stage === "init") setStatus("busy", "Starting the WebAssembly runtime…");
      if (data.stage === "download") {
        loadingFromCache = false;
        setStatus("loading", "Downloading the model (343 MB, first visit only)…", 0);
      }
      if (data.stage === "cache") {
        loadingFromCache = true;
        setStatus("loading", "Loading the model from your browser's cache…", 0);
      }
      if (data.stage === "build") setStatus("busy", "Preparing the model…");
      break;

    case "progress": {
      const pct = data.total ? (data.loaded / data.total) * 100 : null;
      const verb = loadingFromCache ? "Loading from cache" : "Downloading the model";
      setStatus("loading", data.total
        ? `${verb}: ${mb(data.loaded)} of ${mb(data.total)} MB`
        : `${verb}: ${mb(data.loaded)} MB`, pct);
      break;
    }

    case "ready":
      modelReady = true;
      setStatus("ready", data.fromCache
        ? `Model ready. Loaded from cache in ${seconds(data.downloadMs + data.buildMs)} s.`
        : `Model ready. Downloaded in ${seconds(data.downloadMs)} s; it's cached for next time.`, 100);
      if (queued) {
        const { id, bytes } = queued;
        queued = null;
        if (id === latestId) {
          setGuessState("Looking at your photo…");
          startWorking("Running the model:");
          worker.postMessage({ type: "predict", id, bytes }, [bytes]);
        }
      }
      break;

    case "result":
      if (data.id !== latestId) return;
      stopWorking();
      results.dataset.busy = "false";
      setGuessState("");
      renderResults(data.top);
      timing.textContent = `Took ${seconds(data.ms)} s on this device.`;
      break;

    case "error":
      if (data.kind === "load") {
        modelReady = false;
        modelFailed = true;
        setStatus("error", `The model couldn't be loaded. ${data.message} Reload the page to try again.`);
        failQueued("No guesses until the model loads.");
        return;
      }
      console.error(data.message);
      if (data.kind === "crash") {
        // The wasm instance is unusable after a trap: start a fresh worker,
        // which reloads the model (from the cache when available).
        startWorker();
      }
      if (data.id !== latestId) return;
      stopWorking();
      results.dataset.busy = "false";
      results.replaceChildren();
      setGuessState({
        unreadable: "That file couldn't be read as an image. Try a JPEG, PNG, WebP, GIF, BMP or TIFF photo.",
        crash: "The model ran out of memory or crashed on this photo, so it's being reloaded. Try a smaller photo.",
      }[data.kind] ?? `The model couldn't classify this photo: ${data.message}`, "error");
      break;
  }
}

function onWorkerError(e) {
  modelReady = false;
  modelFailed = true;
  setStatus("error", `The model worker failed to start (${e.message || "unknown error"}). Try a recent version of Chrome, Firefox, Safari or Edge.`);
  failQueued("No guesses until the model loads.");
}

let worker = null;
function startWorker() {
  worker?.terminate();
  modelReady = false;
  modelFailed = false;
  worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
  worker.addEventListener("message", onWorkerMessage);
  worker.addEventListener("error", onWorkerError);
  worker.postMessage({ type: "load", weightsUrl });
}

startWorker();
