// Runs the model off the main thread so the page stays responsive.
//
// Messages in:  { type: "load", weightsUrl }
//               { type: "predict", id, bytes }      bytes: ArrayBuffer of the image file
// Messages out: { type: "progress", loaded, total }
//               { type: "status", stage }           "init" | "download" | "cache" | "build"
//               { type: "ready", fromCache, downloadMs, buildMs }
//               { type: "result", id, top, ms }     top: [{ index, label, probability }]
//               { type: "error", id, message, fatal }

import init, { Classifier } from "./pkg/vit_pet_wasm.js";

const CACHE_NAME = "vit-pet-classifier-weights-v1";

let model = null;

const post = (msg) => self.postMessage(msg);

// Reads a response body into a single preallocated buffer while reporting
// progress. Avoids holding both a list of chunks and a joined copy.
async function readWithProgress(response) {
  const total = Number(response.headers.get("Content-Length")) || 0;
  const reader = response.body.getReader();
  let buffer = new Uint8Array(total || 64 << 20);
  let loaded = 0;
  let lastPost = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (loaded + value.length > buffer.length) {
      // No or wrong Content-Length: grow geometrically.
      const bigger = new Uint8Array(Math.max(buffer.length * 2, loaded + value.length));
      bigger.set(buffer.subarray(0, loaded));
      buffer = bigger;
    }
    buffer.set(value, loaded);
    loaded += value.length;
    const now = performance.now();
    if (now - lastPost > 100) {
      post({ type: "progress", loaded, total });
      lastPost = now;
    }
  }
  post({ type: "progress", loaded, total: total || loaded });
  if (total && loaded !== total) {
    throw new Error(`Model download stopped at ${loaded} of ${total} bytes.`);
  }
  return loaded === buffer.length ? buffer : buffer.slice(0, loaded);
}

// Returns the weights from the Cache API if present, otherwise downloads
// and stores them. The URL is pinned to a commit, so it never goes stale.
async function fetchWeights(url) {
  const cache = "caches" in self ? await caches.open(CACHE_NAME).catch(() => null) : null;
  const cached = cache ? await cache.match(url) : null;
  if (cached) {
    post({ type: "status", stage: "cache" });
    return { bytes: await readWithProgress(cached), fromCache: true };
  }

  post({ type: "status", stage: "download" });
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`Model download failed: HTTP ${response.status} from ${new URL(url).host}.`);
  }
  const bytes = await readWithProgress(response);
  if (cache) {
    try {
      await cache.put(url, new Response(bytes, {
        headers: { "Content-Type": "application/octet-stream", "Content-Length": String(bytes.length) },
      }));
    } catch (e) {
      // Quota exceeded or private mode: the page still works, it just
      // downloads again next visit.
      console.warn("Could not cache model weights:", e);
    }
  }
  return { bytes, fromCache: false };
}

async function load(weightsUrl) {
  post({ type: "status", stage: "init" });
  await init();

  const t0 = performance.now();
  let { bytes, fromCache } = await fetchWeights(weightsUrl);
  const downloadMs = performance.now() - t0;

  post({ type: "status", stage: "build" });
  const t1 = performance.now();
  model = Classifier.load(bytes); // copies into wasm memory
  bytes = null; // let the JS copy be collected
  const buildMs = performance.now() - t1;

  post({ type: "ready", fromCache, downloadMs, buildMs });
}

self.addEventListener("message", async ({ data }) => {
  if (data.type === "load") {
    try {
      await load(data.weightsUrl);
    } catch (e) {
      post({ type: "error", message: String(e?.message ?? e), fatal: true });
    }
  } else if (data.type === "predict") {
    try {
      if (!model) throw new Error("The model is not loaded yet.");
      const t0 = performance.now();
      const top = JSON.parse(model.predict(new Uint8Array(data.bytes)));
      post({ type: "result", id: data.id, top, ms: performance.now() - t0 });
    } catch (e) {
      post({ type: "error", id: data.id, message: String(e?.message ?? e), fatal: false });
    }
  }
});
