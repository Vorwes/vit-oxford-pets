// Messages in:  { type: "load", weightsUrl }
//               { type: "predict", id, bytes }      bytes: ArrayBuffer of the image file
// Messages out: { type: "progress", loaded, total }  total is 0 when unknown
//               { type: "status", stage }           "init" | "download" | "cache" | "build"
//               { type: "ready", fromCache, downloadMs, buildMs }
//               { type: "result", id, top, ms }     top: [{ index, label, probability }]
//               { type: "error", id, message, kind } kind: "load" | "unreadable" | "crash" | "failed"

import init, { Classifier } from "./pkg/vit_pet_wasm.js";
import { readWithProgress as readBody } from "./download.js";

const CACHE_PREFIX = "vit-pet-classifier-weights-";
const CACHE_NAME = `${CACHE_PREFIX}v1`;
// Must match UNREADABLE_IMAGE in wasm/src/lib.rs.
const UNREADABLE_IMAGE = "Unreadable image";

let model = null;

const post = (msg) => self.postMessage(msg);
const readWithProgress = (response) =>
  readBody(response, (loaded, total) => post({ type: "progress", loaded, total }));

async function openCache() {
  if (!("caches" in self)) return null;
  return caches.open(CACHE_NAME).catch(() => null);
}

// Keeps only the current weights: entries for other URLs and caches from
// older CACHE_NAME versions would otherwise pile up at 343 MB each.
async function pruneCaches(cache, keepUrl) {
  for (const request of await cache.keys()) {
    if (request.url !== keepUrl) await cache.delete(request);
  }
  for (const name of await caches.keys()) {
    if (name.startsWith(CACHE_PREFIX) && name !== CACHE_NAME) await caches.delete(name);
  }
}

function build(bytes) {
  post({ type: "status", stage: "build" });
  const t0 = performance.now();
  model = Classifier.load(bytes);
  return performance.now() - t0;
}

async function load(url) {
  post({ type: "status", stage: "init" });
  await init();
  const cache = await openCache();

  const t0 = performance.now();
  const cached = cache ? await cache.match(url) : null;
  if (cached) {
    post({ type: "status", stage: "cache" });
    try {
      const bytes = await readWithProgress(cached);
      const downloadMs = performance.now() - t0;
      const buildMs = build(bytes);
      post({ type: "ready", fromCache: true, downloadMs, buildMs });
      return;
    } catch (e) {
      // A cached copy that can't be read or built would fail on every
      // visit; drop it and download again.
      console.warn("Discarding unusable cached weights:", e);
      await cache.delete(url);
    }
  }

  const t1 = performance.now();
  post({ type: "status", stage: "download" });
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`Model download failed: HTTP ${response.status} from ${new URL(url).host}.`);
  }
  const bytes = await readWithProgress(response);
  const downloadMs = performance.now() - t1;
  // Built before caching, so a bad download is never stored.
  const buildMs = build(bytes);

  if (cache) {
    try {
      await cache.put(url, new Response(bytes, {
        headers: { "Content-Type": "application/octet-stream", "Content-Length": String(bytes.length) },
      }));
      await pruneCaches(cache, url);
    } catch (e) {
      // Quota exceeded or private mode: the page still works, it just
      // downloads again next visit.
      console.warn("Could not cache model weights:", e);
    }
  }
  post({ type: "ready", fromCache: false, downloadMs, buildMs });
}

function errorKind(e) {
  // A trap (panic, out of memory) leaves the wasm instance unusable.
  if (e instanceof WebAssembly.RuntimeError) return "crash";
  if (String(e?.message).startsWith(UNREADABLE_IMAGE)) return "unreadable";
  return "failed";
}

self.addEventListener("message", async ({ data }) => {
  if (data.type === "load") {
    try {
      await load(data.weightsUrl);
    } catch (e) {
      model = null;
      post({ type: "error", message: String(e?.message ?? e), kind: "load" });
    }
  } else if (data.type === "predict") {
    try {
      if (!model) throw new Error("The model is not loaded yet.");
      const t0 = performance.now();
      const top = JSON.parse(model.predict(new Uint8Array(data.bytes)));
      post({ type: "result", id: data.id, top, ms: performance.now() - t0 });
    } catch (e) {
      const kind = errorKind(e);
      if (kind === "crash") model = null;
      post({ type: "error", id: data.id, message: String(e?.message ?? e), kind });
    }
  }
});
