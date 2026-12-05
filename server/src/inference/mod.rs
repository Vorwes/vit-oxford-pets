use anyhow::Result;
use candle_core::{DType, Device};
use candle_nn::VarBuilder;
use std::fs;
pub use vit_pet_core::ImageClassifier;

/// Loads `config.json` and memory-maps `model.safetensors` from `model_path`.
/// File access lives here so the shared core stays free of filesystem code.
pub fn load_classifier(model_path: &str) -> Result<ImageClassifier> {
    let raw_config = fs::read_to_string(format!("{}/config.json", model_path))?;

    let device = Device::Cpu;
    let vb = unsafe {
        VarBuilder::from_mmaped_safetensors(
            &[format!("{}/model.safetensors", model_path)],
            DType::F32,
            &device,
        )?
    };

    ImageClassifier::from_var_builder(&raw_config, vb)
}
