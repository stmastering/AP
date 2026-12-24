//! SCRFD-10G-KPS ONNX detector. Returns boxes, not synthetic face meshes.
use crate::{AiError, FaceBox, FaceLandmarks, FaceLandmarker as FaceLandmarkerContract};
use ndarray::Array4;
use ort::{environment::Environment, session::Session, value::Tensor};
use std::{path::Path, sync::Mutex};
const INPUT: usize = 640;
const STRIDES: [usize; 3] = [8, 16, 32];
const SCORE_THRESHOLD: f32 = 0.35;
const NMS_THRESHOLD: f32 = 0.40;
const MAX_FACES: usize = 50;
pub struct ScrfdFaceDetector { session: Mutex<Session> }
impl ScrfdFaceDetector {
    /// Standalone loader for applications where AP owns ONNX Runtime.
    pub fn load(model_path: impl AsRef<Path>) -> Result<Self, AiError> {
        let environment = ort::init()
            .with_name("HumanPro")
            .with_telemetry(false)
            .build()
            .map_err(|e| AiError::ModelUnavailable(format!("ONNX Runtime environment: {e}")))?;
        Self::load_with_environment(model_path, &environment)
    }

    /// Use the host application's process-wide ONNX Runtime environment.
    pub fn load_with_environment(
        model_path: impl AsRef<Path>,
        environment: &Environment,
    ) -> Result<Self, AiError> {
        let session = Session::builder(environment)
            .map_err(|e| AiError::ModelUnavailable(format!("SCRFD session: {e}")))?
            .with_intra_threads(4)
            .map_err(|e| AiError::ModelUnavailable(format!("SCRFD thread config: {e}")))?
            .commit_from_file(model_path)
            .map_err(|e| AiError::ModelUnavailable(format!("SCRFD model: {e}")))?;
        if session.inputs().len() != 1 || session.outputs().len() != 9 {
            return Err(AiError::ModelUnavailable("SCRFD-10G-KPS must expose one input and nine outputs".into()));
        }
        Ok(Self { session: Mutex::new(session) })
    }
}
impl FaceLandmarkerContract for ScrfdFaceDetector {
    fn detect(&self, rgb: &[u8], width: u32, height: u32) -> Result<Vec<FaceLandmarks>, AiError> {
        let expected = (width as usize).checked_mul(height as usize).and_then(|n| n.checked_mul(3))
            .ok_or_else(|| AiError::Inference("SCRFD image dimensions overflow".into()))?;
        if width == 0 || height == 0 || rgb.len() != expected { return Err(AiError::Inference("SCRFD expects tightly packed RGB8 input".into())); }
        let scale = (INPUT as f32 / width as f32).min(INPUT as f32 / height as f32);
        let rw = ((width as f32 * scale).round_ties_even() as usize).clamp(1, INPUT);
        let rh = ((height as f32 * scale).round_ties_even() as usize).clamp(1, INPUT);
        let image = image::RgbImage::from_raw(width, height, rgb.to_vec()).ok_or_else(|| AiError::Inference("SCRFD could not construct RGB image".into()))?;
        let resized = image::imageops::resize(&image, rw as u32, rh as u32, image::imageops::FilterType::Triangle);
        let mut nchw = vec![-127.5f32 / 128.0; 3 * INPUT * INPUT];
        for y in 0..rh { for x in 0..rw {
            let p = resized.get_pixel(x as u32, y as u32).0; let i = y * INPUT + x;
            for c in 0..3 { nchw[c * INPUT * INPUT + i] = (p[c] as f32 - 127.5) / 128.0; }
        }}
        let tensor = Tensor::from_array(Array4::from_shape_vec((1, 3, INPUT, INPUT), nchw)
            .map_err(|e| AiError::Inference(format!("SCRFD input tensor: {e}")))?)
            .map_err(|e| AiError::Inference(format!("SCRFD tensor allocation: {e}")))?;
        let mut session = self.session.lock().map_err(|_| AiError::Inference("SCRFD session mutex poisoned".into()))?;
        let outputs = session.run(ort::inputs![tensor]).map_err(|e| AiError::Inference(format!("SCRFD ONNX inference: {e}")))?;
        let mut candidates: Vec<(FaceBox, f32)> = Vec::new();
        for (level, stride) in STRIDES.iter().copied().enumerate() {
            let scores = outputs[level].try_extract_array::<f32>().map_err(|e| AiError::Inference(format!("SCRFD score output: {e}")))?;
            let boxes = outputs[level + 3].try_extract_array::<f32>().map_err(|e| AiError::Inference(format!("SCRFD box output: {e}")))?;
            let score_values = scores.as_slice().ok_or_else(|| AiError::Inference("SCRFD scores are not contiguous".into()))?;
            let box_values = boxes.as_slice().ok_or_else(|| AiError::Inference("SCRFD boxes are not contiguous".into()))?;
            let grid = INPUT / stride; let count = grid * grid * 2;
            if score_values.len() != count || box_values.len() != count * 4 {
                return Err(AiError::Inference(format!("unexpected SCRFD output size at stride {stride}: scores={}, boxes={}", score_values.len(), box_values.len())));
            }
            for (index, score) in score_values.iter().copied().enumerate() {
                 if !score.is_finite() || score < SCORE_THRESHOLD { continue; }
                let cell = index / 2; let cx = (cell % grid) as f32 * stride as f32; let cy = (cell / grid) as f32 * stride as f32;
                let offset = index * 4;
                let b = FaceBox {
                    left: ((cx - box_values[offset] * stride as f32) / scale / width as f32).clamp(0.0, 1.0),
                    top: ((cy - box_values[offset + 1] * stride as f32) / scale / height as f32).clamp(0.0, 1.0),
                    right: ((cx + box_values[offset + 2] * stride as f32) / scale / width as f32).clamp(0.0, 1.0),
                    bottom: ((cy + box_values[offset + 3] * stride as f32) / scale / height as f32).clamp(0.0, 1.0),
                };
                if b.area() > 0.0 { candidates.push((b, score)); }
            }
        }
        candidates.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut accepted: Vec<(FaceBox, f32)> = Vec::new();
        for candidate in candidates {
            if accepted.iter().any(|(kept, _)| candidate.0.iou(*kept) > NMS_THRESHOLD) { continue; }
            accepted.push(candidate); if accepted.len() >= MAX_FACES { break; }
        }
        Ok(accepted.into_iter().map(|(bounds, _)| FaceLandmarks { points: Vec::new(), bounds_override: Some(bounds) }).collect())
    }
}
