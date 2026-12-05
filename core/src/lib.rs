//! Platform-independent core of the ViT pet classifier.
//!
//! Everything here works on bytes and tensors only: no filesystem, no async
//! runtime, no web framework. The axum server (`server/`) and the browser
//! build (`wasm/`) both call into this crate, so they run the same model code
//! and the same preprocessing.

pub mod classifier;
pub mod preprocessing;

pub use classifier::{ImageClassifier, Prediction, top_k};
pub use preprocessing::preprocess_image;
