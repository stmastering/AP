//! ML runtime contracts; concrete MediaPipe/ONNX/LiteRT types stay in adapters.
use std::path::Path;
use thiserror::Error;
#[derive(Debug, Error)]
pub enum AiError {
    #[error("model unavailable: {0}")] ModelUnavailable(String),
    #[error("inference failed: {0}")] Inference(String),
    #[error("runtime adapter is not configured")] RuntimeUnavailable,
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NormalizedPoint { pub x: f32, pub y: f32, pub z: Option<f32> }
#[derive(Debug, Clone, PartialEq)]
pub struct FaceLandmarks { pub points: Vec<NormalizedPoint> }
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelRuntime { MediaPipe, OnnxRuntime, LiteRt }
pub trait FaceLandmarker: Send + Sync {
    fn detect(&self, rgb: &[u8], width: u32, height: u32) -> Result<Vec<FaceLandmarks>, AiError>;
}
pub trait ModelProvider: Send + Sync {
    fn runtime(&self) -> ModelRuntime;
    fn load_model(&mut self, path: &Path) -> Result<(), AiError>;
}
