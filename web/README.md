---
title: ViT Pet Classifier in the Browser
emoji: 🐾
colorFrom: blue
colorTo: yellow
sdk: static
app_file: index.html
pinned: false
license: mit
models:
  - Vorwes/vit-pet-classifier
short_description: Pet breed classifier running in-browser via WebAssembly
---

# ViT pet classifier, in your browser

Upload a photo of a cat or dog and get the five most likely of 37 breeds
(Oxford-IIIT Pet). Inference runs entirely in the browser: the Rust/candle
model from [github.com/Vorwes/vit-oxford-pets](https://github.com/Vorwes/vit-oxford-pets)
compiled to WebAssembly, running in a Web Worker. No server.

Weights (343 MB, f32 safetensors) are fetched once from
[Vorwes/vit-pet-classifier](https://huggingface.co/Vorwes/vit-pet-classifier)
and kept in the browser's Cache API.

Example photos are from the Oxford-IIIT Pet dataset (Parkhi et al., 2012,
CC BY-SA 4.0).
