# **Vision Transformer (ViT) Pet Classifier**

This is an end-to-end Machine Learning project where I fine-tuned a vision transformer (google's vit-base-patch16-224-in21k) on the Oxford-IIIT Pet dataset using Python, and then served this fine-tuned model via a highly optimized asynchronous Rust backend.

**Try it in your browser:** [huggingface.co/spaces/Vorwes/vit-pet-classifier](https://huggingface.co/spaces/Vorwes/vit-pet-classifier). Inference runs on your device in WebAssembly, with no server involved.

---
## **Project Structure**
- `/training` holds the training and testing code (**Python**).
- `/core` is the shared Rust library: model definition, weight loading from bytes, image preprocessing and top-k. No I/O, so it compiles for both the server and the browser.
- `/server` holds the axum API server (**Rust**), built on `core`.
- `/wasm` is a small wasm-bindgen wrapper around `core` for the browser.
- `/web` is the static page deployed to the Hugging Face Space (plain HTML, CSS and JS).
- `/tests/parity` checks the wasm build against native; `/tests/browser` is the Playwright test for the page.

----
## **Usage**
1. Clone the repository.
2. Setup the Python environment (requires [uv](https://docs.astral.sh/uv/)):
```bash
cd training
uv sync
```
3. Run the training script:
```bash
uv run python -m src.train
```
4. Run the server (running it with --release is necessary as it significantly speeds up the server):
```bash
cd server
cargo run --release
```
5. Now the API is accessible at `http://0.0.0.0:3000/predict`.
6. You can then test it using:
```bash
curl -X POST http://localhost:3000/predict -F "image=@test_image.jpg"
```
Expected Result:
```json
{"label": "breed_name"}
```
---
## **Huggingface**
The model is also available on [Huggingface](https://huggingface.co/Vorwes/vit-pet-classifier).

The model can also be used through a live Huggingface space:
```bash
curl -X POST https://vorwes-vit-oxford-pets.hf.space/predict -F "image=@test_image.jpg"
```

----
## **In-browser demo**
### How it works
1. `core` holds the ViT model (candle), the preprocessing (resize to 224×224 with a triangle filter, normalize with mean and std 0.5) and top-k. The server and the browser both call this one crate, so they run identical code.
2. `wasm` compiles `core` to WebAssembly with SIMD (`wasm32-unknown-unknown`, `+simd128`) and exposes `Classifier.load(weights)` and `predict(imageBytes)`, which returns the top 5 labels and probabilities as JSON.
3. The page runs that module in a Web Worker. On the first visit it downloads `model.safetensors` (343 MB, f32) from the [model repo](https://huggingface.co/Vorwes/vit-pet-classifier), pinned to a commit, and stores it with the Cache API. Later visits load from the cache.
4. The browser sends the original image file bytes to wasm, which decodes and resizes them in Rust. It doesn't use a canvas, so the results match the server's.

On a desktop CPU one prediction takes about 2 seconds in the browser and the wasm module is 3 MB.

### Build, test and deploy
```bash
rustup target add wasm32-unknown-unknown && cargo install wasm-pack
scripts/build-web.sh                       # builds web/pkg
python3 -m http.server -d web 8000         # open http://localhost:8000
node tests/parity/parity.mjs               # native vs wasm on 37 images (needs models/vit-pets-final)
cd tests/browser && npm ci && npx playwright install chromium && npx playwright test
BASE_URL=https://vorwes-vit-pet-classifier.static.hf.space npx playwright test   # against the Space
scripts/deploy-space.sh                    # build and upload to the Space (needs `hf auth login`)
```

----
## **Specific Details**
For more details on the project, check out the README.md files in the `/training` and `/server` directories.
