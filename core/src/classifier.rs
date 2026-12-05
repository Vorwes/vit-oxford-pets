use anyhow::Result;
use candle_core::{D, DType, Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::vit::{Config, Model as VisionTransformer};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Deserialize)]
struct ModelConfig {
    id2label: HashMap<String, String>,
}

/// One entry of a top-k result.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Prediction {
    pub index: usize,
    pub label: String,
    pub probability: f32,
}

#[derive(Debug)]
pub struct ImageClassifier {
    model: VisionTransformer,
    config: ModelConfig,
}

impl ImageClassifier {
    /// Builds the model from the Hugging Face `config.json` contents and a
    /// `VarBuilder` that holds the weights. The caller decides where the
    /// weights come from (memory-mapped file on the server, bytes in wasm).
    pub fn from_var_builder(config_json: &str, vb: VarBuilder) -> Result<Self> {
        let config: Config = serde_json::from_str(config_json)?;
        let label_config: ModelConfig = serde_json::from_str(config_json)?;
        let num_labels: usize = label_config.id2label.len();

        let model = VisionTransformer::new(&config, num_labels, vb)?;

        Ok(Self {
            model,
            config: label_config,
        })
    }

    /// Builds the model from `model.safetensors` bytes held in memory.
    /// The buffer is released once the model has been constructed.
    pub fn from_safetensors_bytes(
        config_json: &str,
        weights: Vec<u8>,
        device: &Device,
    ) -> Result<Self> {
        let vb = VarBuilder::from_buffered_safetensors(weights, DType::F32, device)?;
        Self::from_var_builder(config_json, vb)
    }

    pub fn num_labels(&self) -> usize {
        self.config.id2label.len()
    }

    fn get_label(&self, max_index: u32) -> Result<String> {
        Ok(self
            .config
            .id2label
            .get(&max_index.to_string())
            .unwrap_or(&"Unknown".to_string())
            .clone())
    }

    /// Raw logits for a preprocessed `(1, 3, 224, 224)` image tensor.
    pub fn logits(&self, img: &Tensor) -> Result<Tensor> {
        Ok(self.model.forward(img)?)
    }

    /// Label of the highest logit. This is what the server's `/predict`
    /// returns, unchanged from before the workspace split.
    pub fn predict(&self, img: Tensor) -> Result<String> {
        let logits = self.logits(&img)?;

        let max_index = logits.squeeze(0)?.argmax(0)?.to_scalar::<u32>()?;
        self.get_label(max_index)
    }

    /// Softmax probabilities over all classes for one preprocessed image.
    pub fn probabilities(&self, img: &Tensor) -> Result<Vec<f32>> {
        let logits = self.logits(img)?.squeeze(0)?;
        let probs = candle_nn::ops::softmax(&logits, D::Minus1)?;
        Ok(probs.to_vec1::<f32>()?)
    }

    /// The `k` most likely classes with their softmax probabilities,
    /// most likely first.
    pub fn predict_top_k(&self, img: &Tensor, k: usize) -> Result<Vec<Prediction>> {
        let probs = self.probabilities(img)?;
        top_k(&probs, k)
            .into_iter()
            .map(|(index, probability)| {
                Ok(Prediction {
                    index,
                    label: self.get_label(index as u32)?,
                    probability,
                })
            })
            .collect()
    }
}

/// Indices and values of the `k` largest entries, largest first. Ties keep
/// the lower index first, matching `argmax`. NaNs sort last.
pub fn top_k(values: &[f32], k: usize) -> Vec<(usize, f32)> {
    let mut indexed: Vec<(usize, f32)> = values.iter().copied().enumerate().collect();
    indexed.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or_else(|| a.1.is_nan().cmp(&b.1.is_nan()))
            .then(a.0.cmp(&b.0))
    });
    indexed.truncate(k);
    indexed
}

#[cfg(test)]
mod tests {
    use super::top_k;

    #[test]
    fn top_k_orders_descending() {
        let v = [0.1, 0.5, 0.2, 0.15, 0.05];
        let got = top_k(&v, 3);
        assert_eq!(got, vec![(1, 0.5), (2, 0.2), (3, 0.15)]);
    }

    #[test]
    fn top_k_handles_k_larger_than_len_and_ties() {
        let v = [0.3, 0.3, 0.4];
        assert_eq!(top_k(&v, 10), vec![(2, 0.4), (0, 0.3), (1, 0.3)]);
    }

    #[test]
    fn top_k_puts_nan_last() {
        let v = [f32::NAN, 0.2, 0.8];
        let got = top_k(&v, 3);
        assert_eq!(got[0], (2, 0.8));
        assert_eq!(got[1], (1, 0.2));
        assert!(got[2].1.is_nan());
    }
}
