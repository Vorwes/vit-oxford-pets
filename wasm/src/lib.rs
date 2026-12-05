//! Browser bindings for the pet classifier.
//!
//! JS usage (inside a Web Worker):
//! ```js
//! import init, { Classifier } from "./pkg/vit_pet_wasm.js";
//! await init();
//! const model = Classifier.load(weightsUint8Array);
//! const top5 = JSON.parse(model.predict(imageFileBytes));
//! ```
//! The image bytes are the original file (JPEG, PNG, ...). Decoding and
//! resizing happen here, in the same Rust code the server uses, so the
//! results match the native path.

use candle_core::Device;
use vit_pet_core::{ImageClassifier, preprocess_image};
use wasm_bindgen::prelude::*;

/// `config.json` from the model repo, pinned to the same revision as the
/// weights the page downloads. Holds the architecture and the 37 labels.
const CONFIG_JSON: &str = include_str!("../assets/config.json");

const TOP_K: usize = 5;

/// Prefix of the error `predict` returns when the bytes can't be decoded as
/// an image. The page's worker matches on it (UNREADABLE_IMAGE in web/worker.js).
const UNREADABLE_IMAGE: &str = "Unreadable image";

#[wasm_bindgen]
pub struct Classifier {
    model: ImageClassifier,
}

fn js_err(e: anyhow::Error) -> JsError {
    JsError::new(&format!("{e:#}"))
}

#[wasm_bindgen]
impl Classifier {
    /// Builds the model from the bytes of `model.safetensors`.
    pub fn load(weights: Vec<u8>) -> Result<Classifier, JsError> {
        console_error_panic_hook::set_once();
        let model = ImageClassifier::from_safetensors_bytes(CONFIG_JSON, weights, &Device::Cpu)
            .map_err(js_err)?;
        Ok(Classifier { model })
    }

    /// Classifies an encoded image file. Returns a JSON array of the top 5
    /// classes: `[{"index": 36, "label": "yorkshire_terrier", "probability": 0.98}, ...]`.
    pub fn predict(&self, image: &[u8]) -> Result<String, JsError> {
        self.predict_top_k(image, TOP_K)
    }

    #[wasm_bindgen(js_name = predictTopK)]
    pub fn predict_top_k(&self, image: &[u8], k: usize) -> Result<String, JsError> {
        let tensor = preprocess_image(image, &Device::Cpu)
            .map_err(|e| JsError::new(&format!("{UNREADABLE_IMAGE}: {e:#}")))?;
        let top = self.model.predict_top_k(&tensor, k).map_err(js_err)?;
        Ok(serde_json::to_string(&top)?)
    }

    #[wasm_bindgen(js_name = numLabels)]
    pub fn num_labels(&self) -> usize {
        self.model.num_labels()
    }
}
