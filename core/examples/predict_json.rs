//! Native half of the wasm parity test (tests/parity/parity.mjs).
//!
//! Usage: cargo run --release -p vit-pet-core --example predict_json -- <model_dir> <image>...
//! Prints one JSON object: { "<image path>": [p0, p1, ... p36], ... }
//! with the softmax probability for every class, in label-index order.

use anyhow::{Context, Result};
use candle_core::Device;
use std::collections::BTreeMap;
use vit_pet_core::{ImageClassifier, preprocess_image};

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let model_dir = args.next().context("missing <model_dir>")?;
    let images: Vec<String> = args.collect();

    let config = std::fs::read_to_string(format!("{model_dir}/config.json"))?;
    let weights = std::fs::read(format!("{model_dir}/model.safetensors"))?;
    let device = Device::Cpu;
    let model = ImageClassifier::from_safetensors_bytes(&config, weights, &device)?;

    let mut out = BTreeMap::new();
    for path in images {
        let bytes = std::fs::read(&path).with_context(|| format!("reading {path}"))?;
        let tensor = preprocess_image(&bytes, &device)?;
        out.insert(path, model.probabilities(&tensor)?);
    }
    println!("{}", serde_json::to_string(&out)?);
    Ok(())
}
