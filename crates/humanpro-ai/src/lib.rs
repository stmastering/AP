//! Portrait AI contracts and deterministic, runtime-independent geometry/masking.
mod face;
mod mask;
mod retouch;
#[cfg(feature = "mediapipe-runtime")]
pub mod mediapipe_adapter;
#[cfg(feature = "onnx-runtime")]
pub mod onnx_adapter;
#[cfg(feature = "litert-runtime")]
pub mod litert_adapter;
pub use face::{deduplicate_faces, map_tile_landmarks, segmentation_crop, FaceBox, FaceCropRect, FaceLandmarks, NormalizedPoint};
pub use mask::{build_skin_mask, rasterize_polygon, LabelMap, MaskError, BISENET_EAR_CLASSES, BISENET_PROTECTED_CLASSES, BISENET_SKIN_CLASSES};
pub use retouch::{AbpnModelContract, RetouchError, RetouchEngine, BLEMISH_INPUT_SIZE, SMOOTH_INPUT_SIZE};
use std::path::Path;
use thiserror::Error;
#[derive(Debug, Error)]
pub enum AiError {
    #[error("model unavailable: {0}")] ModelUnavailable(String),
    #[error("inference failed: {0}")] Inference(String),
    #[error("runtime adapter is not configured")] RuntimeUnavailable,
    #[error(transparent)] Mask(#[from] MaskError),
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelRuntime { MediaPipe, OnnxRuntime, LiteRt }
pub trait FaceLandmarker: Send + Sync {
    fn detect(&self, rgb: &[u8], width: u32, height: u32) -> Result<Vec<FaceLandmarks>, AiError>;
}
pub trait FaceParser: Send + Sync {
    fn parse(&self, rgb: &[u8], width: u32, height: u32) -> Result<LabelMap, AiError>;
}
pub trait ModelProvider: Send + Sync {
    fn runtime(&self) -> ModelRuntime;
    fn load_model(&mut self, path: &Path) -> Result<(), AiError>;
}
