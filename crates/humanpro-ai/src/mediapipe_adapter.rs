//! Native MediaPipe Tasks C API adapter for the existing 478-point Face Landmarker.
use crate::{AiError, FaceLandmarker as FaceLandmarkerContract, FaceLandmarks, NormalizedPoint};
use mediapipe::{Confidence, FaceLandmarker as MpFaceLandmarker, Image, ModelSource, Size};
use std::{num::NonZeroU32, path::Path, sync::Mutex};

pub struct MediaPipeFaceLandmarker {
    inner: Mutex<MpFaceLandmarker>,
}

impl MediaPipeFaceLandmarker {
    /// Load the packaged MediaPipe native DLL before constructing the task runtime.
    /// Call this during application startup, before worker threads are created.
    pub fn load_with_runtime(
        model_path: impl AsRef<Path>,
        runtime_library: impl AsRef<Path>,
    ) -> Result<Self, AiError> {
        let runtime_library = runtime_library.as_ref();
        if !runtime_library.is_file() {
            return Err(AiError::ModelUnavailable(format!(
                "MediaPipe native runtime DLL is missing: {}",
                runtime_library.display()
            )));
        }
        // MediaPipe resolves its C API library from this process environment variable.
        // Set it before constructing any MediaPipe task/runtime in this process.
        unsafe { std::env::set_var("MEDIAPIPE_LIB", runtime_library); }
        Self::load(model_path)
    }

    pub fn load(model_path: impl AsRef<Path>) -> Result<Self, AiError> {
        let detection = Confidence::new(0.18)
            .map_err(|e| AiError::Inference(e.to_string()))?;
        let presence = Confidence::new(0.18)
            .map_err(|e| AiError::Inference(e.to_string()))?;
        let faces = NonZeroU32::new(50).expect("50 is non-zero");
        // Read via Rust's Unicode-aware filesystem API, then pass model bytes to
        // MediaPipe. This avoids native Windows path conversion issues.
        let model_bytes = std::fs::read(model_path.as_ref())
            .map_err(|e| AiError::ModelUnavailable(format!("Face Landmarker model: {e}")))?;
        if model_bytes.is_empty() {
            return Err(AiError::ModelUnavailable("Face Landmarker model is empty".into()));
        }
        let landmarker = MpFaceLandmarker::builder(ModelSource::bytes(model_bytes))
            .num_faces(faces)
            .min_face_detection_confidence(detection)
            .min_face_presence_confidence(presence)
            .build()
            .map_err(|e| AiError::Inference(format!("MediaPipe initialization: {e}")))?;
        Ok(Self { inner: Mutex::new(landmarker) })
    }
}

impl FaceLandmarkerContract for MediaPipeFaceLandmarker {
    fn detect(&self, rgb: &[u8], width: u32, height: u32) -> Result<Vec<FaceLandmarks>, AiError> {
        let expected = (width as usize).checked_mul(height as usize)
            .and_then(|n| n.checked_mul(3))
            .ok_or_else(|| AiError::Inference("RGB image dimensions overflow".into()))?;
        if width == 0 || height == 0 || rgb.len() != expected {
            return Err(AiError::Inference("MediaPipe expects a tightly packed RGB8 image".into()));
        }
        let image = Image::from_rgb(Size { width, height }, rgb)
            .map_err(|e| AiError::Inference(format!("MediaPipe image creation: {e}")))?;
        let mut landmarker = self.inner.lock()
            .map_err(|_| AiError::Inference("MediaPipe session mutex poisoned".into()))?;
        let result = landmarker.detect(&image)
            .map_err(|e| AiError::Inference(format!("MediaPipe inference: {e}")))?;
        Ok(result.landmarks.into_iter().map(|face| FaceLandmarks { bounds_override: None,
            points: face.into_iter().map(|landmark| NormalizedPoint {
                x: landmark.point.x(),
                y: landmark.point.y(),
                z: Some(landmark.point.z()),
            }).collect(),
        }).collect())
    }
}
