//! Portrait AI contracts and deterministic, runtime-independent geometry/masking.
mod face;
mod mask;
mod retouch;
mod pipeline;
pub use pipeline::PortraitAiPipeline;
#[cfg(feature = "full-ai-runtime")]
pub mod runtime;
#[cfg(feature = "mediapipe-runtime")]
pub mod mediapipe_adapter;
#[cfg(feature = "onnx-runtime")]
pub mod onnx_adapter;
#[cfg(feature = "litert-runtime")]
pub mod litert_adapter;
pub use face::{deduplicate_faces, detection_plan, map_tile_landmarks, segmentation_crop, tile_starts, DetectionPass, FaceBox, FaceCropRect, FaceLandmarks, NormalizedPoint, TileTransform, FACE_DEDUP_IOU, FACE_TILE_OVERLAP, FACE_TILE_SIZE, MAX_DETECTION_FRAME_DIMENSION, MAX_FACE_COUNT, SMALL_FACE_UPSCALE};
pub use mask::{build_skin_mask, convex_hull, rasterize_polygon, resize_label_map_nearest, LabelMap, MaskError, BISENET_EAR_CLASSES, BISENET_PROTECTED_CLASSES, BISENET_SKIN_CLASSES};
pub use retouch::{AbpnModelContract, RetouchError, RetouchEngine, RetouchRequest, BLEMISH_INPUT_SIZE, SMOOTH_INPUT_SIZE};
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
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FaceMaskContext {
    pub image_width: u32,
    pub image_height: u32,
    pub crop: FaceCropRect,
}

/// Build a crop-sized soft skin mask with landmark-derived eye, brow and lip protection.
pub fn build_face_skin_mask(
    parser: &dyn FaceParser,
    crop_rgb: &[u8],
    landmarks: &FaceLandmarks,
    context: FaceMaskContext,
) -> Result<Vec<u8>, AiError> {
    let crop_width = (context.crop.x1 - context.crop.x0) as u32;
    let crop_height = (context.crop.y1 - context.crop.y0) as u32;
    let labels_512 = parser.parse(crop_rgb, crop_width, crop_height)?;
    let labels = resize_label_map_nearest(&labels_512, crop_width, crop_height)?;
    let mut protected = vec![0u8; crop_width as usize * crop_height as usize];
    for polygon in landmarks.protected_feature_polygons(
        context.image_width, context.image_height, context.crop,
    ) {
        let hull = convex_hull(&polygon);
        let contour = rasterize_polygon(crop_width, crop_height, &hull)?;
        for (dst, src) in protected.iter_mut().zip(contour) {
            if src > 0 { *dst = 255; }
        }
    }
    let odd_guard = ((crop_width.min(crop_height) as f32 * 0.012).round_ties_even() as u32).max(3) | 1;
    Ok(build_skin_mask(&labels, Some(&protected), odd_guard / 2, 2.2)?)
}

pub fn composite_face_mask(
    canvas: &mut [u8], image_width: u32, image_height: u32,
    crop: FaceCropRect, crop_mask: &[u8],
) -> Result<(), AiError> {
    let crop_width = (crop.x1 - crop.x0).max(0) as usize;
    let crop_height = (crop.y1 - crop.y0).max(0) as usize;
    let expected = crop_width.checked_mul(crop_height)
        .ok_or_else(|| AiError::Inference("crop mask dimensions overflow".into()))?;
    let image_pixels = (image_width as usize).checked_mul(image_height as usize)
        .ok_or_else(|| AiError::Inference("image dimensions overflow".into()))?;
    if crop_mask.len() != expected || canvas.len() != image_pixels {
        return Err(AiError::Inference("face mask compositing dimensions mismatch".into()));
    }
    for y in 0..crop_height {
        let dst_y = crop.y0 + y as i32;
        if dst_y < 0 || dst_y >= image_height as i32 { continue; }
        for x in 0..crop_width {
            let dst_x = crop.x0 + x as i32;
            if dst_x < 0 || dst_x >= image_width as i32 { continue; }
            let dst = dst_y as usize * image_width as usize + dst_x as usize;
            canvas[dst] = canvas[dst].max(crop_mask[y * crop_width + x]);
        }
    }
    Ok(())
}

pub trait ModelProvider: Send + Sync {
    fn runtime(&self) -> ModelRuntime;
    fn load_model(&mut self, path: &Path) -> Result<(), AiError>;
}
