//! BiSeNet ResNet18 v2 ONNX adapter. Preprocessing matches portrait_ai.py:
//! RGB resize to 512x512, ImageNet normalization, NCHW float32, 19-class argmax.
use crate::{AiError, FaceParser as FaceParserContract, LabelMap};
use ndarray::Array4;
use ort::{environment::Environment, session::Session, value::Tensor};
use std::{path::Path, sync::Mutex};

const INPUT_SIZE: usize = 512;
const CLASSES: usize = 19;
const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];

pub struct OnnxBiSeNetParser {
    session: Mutex<Session>,
}

impl OnnxBiSeNetParser {
    pub fn load(model_path: impl AsRef<Path>) -> Result<Self, AiError> {
        let environment = ort::init()
            .with_name("HumanPro")
            .with_telemetry(false)
            .build()
            .map_err(|e| AiError::ModelUnavailable(format!("ONNX Runtime environment: {e}")))?;
        Self::load_with_environment(model_path, &environment)
    }

    /// Initialize ONNX Runtime from the DLL shipped beside the application.
    /// This standalone entry point must run before any other ONNX Runtime API
    /// is used in the process. Integrated hosts should pass their environment.
    pub fn load_with_runtime(
        model_path: impl AsRef<Path>,
        runtime_dll: impl AsRef<Path>,
    ) -> Result<Self, AiError> {
        let environment = ort::init_from(runtime_dll)
            .map_err(|e| AiError::ModelUnavailable(format!("ONNX Runtime DLL: {e}")))?
            .with_name("HumanPro")
            .with_telemetry(false)
            .build()
            .map_err(|e| AiError::ModelUnavailable(format!("ONNX Runtime environment: {e}")))?;
        Self::load_with_environment(model_path, &environment)
    }

    /// Build a parser using the ONNX Runtime environment owned by the host app.
    /// This is the integration path for RapidRAW: it shares the host's single
    /// process-wide ONNX Runtime environment instead of trying to create one.
    pub fn load_with_environment(
        model_path: impl AsRef<Path>,
        environment: &Environment,
    ) -> Result<Self, AiError> {
        let builder = Session::builder(environment)
            .map_err(|e| AiError::ModelUnavailable(format!("BiSeNet ONNX session: {e}")))?;
        let mut builder = builder.with_intra_threads(4)
            .map_err(|e| AiError::ModelUnavailable(format!("BiSeNet ONNX thread config: {e}")))?;
        let session = builder.commit_from_file(model_path)
            .map_err(|e| AiError::ModelUnavailable(format!("BiSeNet ONNX model: {e}")))?;
        if session.inputs().len() != 1 || session.outputs().is_empty() {
            return Err(AiError::ModelUnavailable("BiSeNet must expose one input and at least one output".into()));
        }
        Ok(Self { session: Mutex::new(session) })
    }
}

impl FaceParserContract for OnnxBiSeNetParser {
    fn parse(&self, rgb: &[u8], width: u32, height: u32) -> Result<LabelMap, AiError> {
        let resized = resize_rgb_linear(rgb, width, height, INPUT_SIZE, INPUT_SIZE)?;
        let plane = INPUT_SIZE * INPUT_SIZE;
        let mut nchw = vec![0.0f32; 3 * plane];
        let (pixels, remainder) = resized.as_chunks::<3>();
        debug_assert!(remainder.is_empty());
        for (i, pixel) in pixels.iter().enumerate() {
            for c in 0..3 {
                nchw[c * plane + i] = (pixel[c] as f32 / 255.0 - MEAN[c]) / STD[c];
            }
        }
        let tensor = Tensor::from_array(
            Array4::from_shape_vec((1, 3, INPUT_SIZE, INPUT_SIZE), nchw)
                .map_err(|e| AiError::Inference(format!("BiSeNet input tensor: {e}")))?,
        ).map_err(|e| AiError::Inference(format!("BiSeNet tensor allocation: {e}")))?;

        let mut session = self.session.lock()
            .map_err(|_| AiError::Inference("BiSeNet session mutex poisoned".into()))?;
        let outputs = session.run(ort::inputs![tensor])
            .map_err(|e| AiError::Inference(format!("BiSeNet ONNX inference: {e}")))?;
        let logits = outputs[0].try_extract_array::<f32>()
            .map_err(|e| AiError::Inference(format!("BiSeNet output tensor: {e}")))?;
        let shape = logits.shape();
        if shape != [1, CLASSES, INPUT_SIZE, INPUT_SIZE] {
            return Err(AiError::Inference(format!("unexpected BiSeNet output shape: {shape:?}")));
        }
        let values = logits.as_slice()
            .ok_or_else(|| AiError::Inference("BiSeNet output is not contiguous".into()))?;
        let mut labels = vec![0u8; plane];
        for pixel in 0..plane {
            let mut best_class = 0usize;
            let mut best_score = f32::NEG_INFINITY;
            for class in 0..CLASSES {
                let score = values[class * plane + pixel];
                if !score.is_finite() {
                    return Err(AiError::Inference("BiSeNet returned NaN/Inf logits".into()));
                }
                if score > best_score {
                    best_score = score;
                    best_class = class;
                }
            }
            labels[pixel] = best_class as u8;
        }
        LabelMap::new(INPUT_SIZE as u32, INPUT_SIZE as u32, labels)
            .map_err(|e| AiError::Inference(e.to_string()))
    }
}

/// OpenCV INTER_LINEAR pixel-centre mapping, including replicated edge samples.
fn resize_rgb_linear(
    src: &[u8], src_width: u32, src_height: u32, dst_width: usize, dst_height: usize,
) -> Result<Vec<u8>, AiError> {
    let expected = (src_width as usize).checked_mul(src_height as usize)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| AiError::Inference("RGB image dimensions overflow".into()))?;
    if src_width == 0 || src_height == 0 || src.len() != expected {
        return Err(AiError::Inference("BiSeNet expects tightly packed RGB8 input".into()));
    }
    let (sw, sh) = (src_width as usize, src_height as usize);
    let mut dst = vec![0u8; dst_width * dst_height * 3];
    let scale_x = sw as f32 / dst_width as f32;
    let scale_y = sh as f32 / dst_height as f32;
    for y in 0..dst_height {
        let fy = (y as f32 + 0.5) * scale_y - 0.5;
        let raw_y0 = fy.floor() as isize;
        let mut y0 = raw_y0;
        let mut y1 = raw_y0 + 1;
        let mut wy = fy - raw_y0 as f32;
        if y0 < 0 { y0 = 0; y1 = 0; wy = 0.0; }
        else if y1 >= sh as isize { y0 = (sh - 1) as isize; y1 = y0; wy = 0.0; }
        for x in 0..dst_width {
            let fx = (x as f32 + 0.5) * scale_x - 0.5;
            let raw_x0 = fx.floor() as isize;
            let mut x0 = raw_x0;
            let mut x1 = raw_x0 + 1;
            let mut wx = fx - raw_x0 as f32;
            if x0 < 0 { x0 = 0; x1 = 0; wx = 0.0; }
            else if x1 >= sw as isize { x0 = (sw - 1) as isize; x1 = x0; wx = 0.0; }
            for c in 0..3 {
                let p00 = src[(y0 as usize * sw + x0 as usize) * 3 + c] as f32;
                let p01 = src[(y0 as usize * sw + x1 as usize) * 3 + c] as f32;
                let p10 = src[(y1 as usize * sw + x0 as usize) * 3 + c] as f32;
                let p11 = src[(y1 as usize * sw + x1 as usize) * 3 + c] as f32;
                let top = p00 + (p01 - p00) * wx;
                let bottom = p10 + (p11 - p10) * wx;
                dst[(y * dst_width + x) * 3 + c] = (top + (bottom - top) * wy).round_ties_even().clamp(0.0, 255.0) as u8;
            }
        }
    }
    Ok(dst)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bilinear_resize_matches_opencv_golden_fixture_with_one_level_tolerance() {
        let mut source = Vec::with_capacity(4 * 3 * 3);
        for y in 0..3u8 {
            for x in 0..4u8 {
                source.extend_from_slice(&[
                    x * 47 + y * 19 + 3,
                    x * 13 + y * 61 + 7,
                    x * 29 + y * 37 + 11,
                ]);
            }
        }
        let expected: [u8; 105] = [
            3,7,11, 20,12,21, 47,19,38, 73,26,54, 100,34,71, 127,41,88, 144,46,98,
            11,31,26, 27,36,36, 54,43,53, 81,51,69, 108,58,86, 135,66,102, 151,70,113,
            22,68,48, 39,73,58, 66,80,75, 93,88,92, 119,95,108, 146,102,125, 163,107,135,
            33,104,70, 50,109,80, 77,117,97, 104,124,114, 131,131,130, 157,139,147, 174,144,157,
            41,129,85, 58,134,95, 84,141,112, 111,148,128, 138,156,145, 165,163,162, 182,168,172,
        ];
        let actual = resize_rgb_linear(&source, 4, 3, 7, 5).unwrap();
        let max_difference = actual.iter().zip(expected).map(|(&a, b)| a.abs_diff(b)).max().unwrap_or(0);
        assert!(max_difference <= 1, "BiSeNet INTER_LINEAR differs from OpenCV by {max_difference} levels");
    }

    #[test]
    fn bilinear_resize_keeps_constant_rgb_exact() {
        let src = [42, 100, 220].repeat(6);
        let out = resize_rgb_linear(&src, 2, 3, 512, 512).unwrap();
        let (pixels, remainder) = out.as_chunks::<3>();
        assert!(remainder.is_empty());
        assert!(pixels.iter().all(|p| *p == [42, 100, 220]));
    }

    #[test]
    fn rejects_invalid_rgb_buffer() {
        assert!(resize_rgb_linear(&[0, 1, 2], 2, 2, 512, 512).is_err());
    }
}
