// Parity test: native candle vs. the wasm build that ships on the Space.
//
// Runs every image in test_images/parity through
//   1. the native core (cargo example `predict_json`), and
//   2. web/pkg/vit_pet_wasm_bg.wasm (the exact file the page loads), in Node,
// then checks that top-1 matches and that every class probability is within
// TOLERANCE. Writes tests/parity/results.json and exits non-zero on failure.
//
// Usage (from the repo root, after scripts/build-web.sh):
//   node tests/parity/parity.mjs [model_dir]
// model_dir defaults to models/vit-pets-final (or $MODEL_PATH).

import { execFileSync } from "node:child_process";
import { readFileSync, readdirSync, writeFileSync } from "node:fs";
import { join, resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const TOLERANCE = 1e-3;
const MIN_IMAGES = 20;

const root = resolve(dirname(fileURLToPath(import.meta.url)), "../..");
const modelDir = resolve(root, process.argv[2] ?? process.env.MODEL_PATH ?? "models/vit-pets-final");
const imageDir = join(root, "test_images/parity");
const images = readdirSync(imageDir).filter((f) => /\.(jpe?g|png)$/i.test(f)).sort()
  .map((f) => join(imageDir, f));
if (images.length < MIN_IMAGES) throw new Error(`need >= ${MIN_IMAGES} images, found ${images.length}`);

const labels = Object.entries(JSON.parse(readFileSync(join(modelDir, "config.json"), "utf8")).id2label)
  .sort((a, b) => Number(a[0]) - Number(b[0])).map(([, v]) => v);
const argmax = (xs) => xs.reduce((best, x, i) => (x > xs[best] ? i : best), 0);

// 1. Native.
console.log(`native: ${images.length} images`);
let t0 = performance.now();
const native = JSON.parse(execFileSync("cargo", [
  "run", "--quiet", "--release", "-p", "vit-pet-core", "--example", "predict_json", "--", modelDir, ...images,
], { cwd: root, maxBuffer: 64 << 20, stdio: ["ignore", "pipe", "inherit"] }).toString());
const nativeMs = performance.now() - t0;

// 2. Wasm (same artifact as the browser).
const pkg = join(root, "web/pkg");
const { default: init, Classifier } = await import(join(pkg, "vit_pet_wasm.js"));
await init({ module_or_path: readFileSync(join(pkg, "vit_pet_wasm_bg.wasm")) });
t0 = performance.now();
const model = Classifier.load(readFileSync(join(modelDir, "model.safetensors")));
const wasmLoadMs = performance.now() - t0;
const k = model.numLabels();

const rows = [];
const wasmTimes = [];
for (const path of images) {
  t0 = performance.now();
  const top = JSON.parse(model.predictTopK(readFileSync(path), k));
  wasmTimes.push(performance.now() - t0);
  const wasm = new Array(k);
  for (const { index, probability } of top) wasm[index] = probability;
  const nat = native[path];
  const maxDiff = Math.max(...nat.map((p, i) => Math.abs(p - wasm[i])));
  const nTop = argmax(nat), wTop = argmax(wasm);
  rows.push({
    image: path.slice(root.length + 1),
    native_top1: labels[nTop], wasm_top1: labels[wTop],
    native_p: +nat[nTop].toFixed(6), wasm_p: +wasm[wTop].toFixed(6),
    max_abs_diff: maxDiff, ok: nTop === wTop && maxDiff <= TOLERANCE,
  });
}

const sorted = [...wasmTimes].sort((a, b) => a - b);
const summary = {
  images: rows.length,
  top1_agreement: rows.filter((r) => r.native_top1 === r.wasm_top1).length,
  max_abs_prob_diff: Math.max(...rows.map((r) => r.max_abs_diff)),
  tolerance: TOLERANCE,
  passed: rows.every((r) => r.ok),
  wasm_size_bytes: readFileSync(join(pkg, "vit_pet_wasm_bg.wasm")).length,
  node_version: process.version,
  wasm_load_ms: Math.round(wasmLoadMs),
  wasm_inference_ms_median: Math.round(sorted[sorted.length >> 1]),
  wasm_inference_ms_min: Math.round(sorted[0]),
  native_total_ms_incl_load: Math.round(nativeMs),
};

console.table(rows.map((r) => ({ ...r, max_abs_diff: r.max_abs_diff.toExponential(2) })));
console.log(summary);
writeFileSync(join(root, "tests/parity/results.json"), JSON.stringify({ summary, rows }, null, 2) + "\n");
if (!summary.passed) { console.error("PARITY FAILED"); process.exit(1); }
console.log("PARITY OK");
