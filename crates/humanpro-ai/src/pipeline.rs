//! End-to-end orchestration for face detection, BiSeNet skin masks and ABPN retouch.
use crate::{
    build_face_skin_mask, composite_face_mask, deduplicate_faces, detection_plan,
    map_tile_landmarks, segmentation_crop, AiError, DetectionPass, FaceBox, FaceMaskContext, TileTransform,
    FaceLandmarker, FaceLandmarks, FaceParser, RetouchEngine,
    FACE_DEDUP_IOU, MAX_DETECTION_FRAME_DIMENSION, MAX_FACE_COUNT, SMALL_FACE_UPSCALE,
};
use image::{imageops::{self, FilterType}, RgbImage};

pub struct PortraitAiPipeline {
    landmarker: Box<dyn FaceLandmarker>,
    parser: Box<dyn FaceParser>,
    retouch: Box<dyn RetouchEngine>,
}

impl PortraitAiPipeline {
    pub fn new(
        landmarker: Box<dyn FaceLandmarker>,
        parser: Box<dyn FaceParser>,
        retouch: Box<dyn RetouchEngine>,
    ) -> Self {
        Self { landmarker, parser, retouch }
    }

    /// Detect unique faces in an RGB8 image, including small faces recovered from enlarged tiles.
    pub fn detect_faces(
        &self, rgb: &[u8], width: u32, height: u32,
    ) -> Result<Vec<FaceLandmarks>, AiError> {
        let frame = rgb_image(rgb, width, height)?;
        let max_dim = width.max(height);
        let (frame, frame_width, frame_height) = if max_dim > MAX_DETECTION_FRAME_DIMENSION {
            let scale = MAX_DETECTION_FRAME_DIMENSION as f32 / max_dim as f32;
            let w = (width as f32 * scale).round().max(1.0) as u32;
            let h = (height as f32 * scale).round().max(1.0) as u32;
            (resize_image(&frame, w, h), w, h)
        } else {
            (frame, width, height)
        };

        let mut candidates = Vec::new();
        for pass in detection_plan(frame_width, frame_height) {
            match pass {
                DetectionPass::FullFrame => {
                    let bytes = frame.as_raw();
                    candidates.extend(self.landmarker.detect(bytes, frame_width, frame_height)?);
                }
                DetectionPass::SmallFaceRecovery => {
                    let w = frame_width.saturating_mul(SMALL_FACE_UPSCALE as u32);
                    let h = frame_height.saturating_mul(SMALL_FACE_UPSCALE as u32);
                    let enlarged = resize_image(&frame, w, h);
                    candidates.extend(self.landmarker.detect(enlarged.as_raw(), w, h)?);
                }
                DetectionPass::Tile { x, y, width: tile_width, height: tile_height } => {
                    let tile = imageops::crop_imm(&frame, x, y, tile_width, tile_height).to_image();
                    let enlarged_width = tile_width.saturating_mul(SMALL_FACE_UPSCALE as u32);
                    let enlarged_height = tile_height.saturating_mul(SMALL_FACE_UPSCALE as u32);
                    let enlarged = resize_image(&tile, enlarged_width, enlarged_height);
                    let found = self.landmarker.detect(
                        enlarged.as_raw(), enlarged_width, enlarged_height,
                    )?;
                    for face in found {
                        candidates.push(map_tile_landmarks(&face.points, TileTransform {
                            tile_x: x, tile_y: y, tile_width, tile_height,
                            source_scale: SMALL_FACE_UPSCALE, frame_width, frame_height,
                        })?);
                    }
                }
            }
        }
        Ok(deduplicate_faces(candidates, FACE_DEDUP_IOU, MAX_FACE_COUNT))
    }

    /// Build the complete BiSeNet skin mask and return source-pixel face boxes.
    pub fn build_skin_mask(
        &self, rgb: &[u8], width: u32, height: u32,
    ) -> Result<(Vec<u8>, Vec<FaceBox>), AiError> {
        let faces = self.detect_faces(rgb, width, height)?;
        let mut canvas = vec![0u8; width as usize * height as usize];
        let mut boxes = Vec::with_capacity(faces.len());
        for landmarks in &faces {
            let bounds = landmarks.bounds()
                .ok_or_else(|| AiError::Inference("face has invalid landmarks".into()))?;
            let pixel_bounds = bounds.to_pixels(width, height);
            boxes.push(pixel_bounds);
            let crop = segmentation_crop(pixel_bounds);
            let crop_width = (crop.x1 - crop.x0) as u32;
            let crop_height = (crop.y1 - crop.y0) as u32;
            let crop_rgb = crop_replicate(rgb, width, height, crop);
            let crop_mask = build_face_skin_mask(
                self.parser.as_ref(), &crop_rgb, landmarks,
                FaceMaskContext { image_width: width, image_height: height, crop },
            )?;
            composite_face_mask(&mut canvas, width, height, crop, &crop_mask)?;
        }
        Ok((canvas, boxes))
    }

    /// Run ABPN smoothing + neural blemish removal, composited through the generated face mask.
    pub fn retouch(
        &self, bgr: &[u8], rgb_for_detection: &[u8], width: u32, height: u32,
        strength: f32,
    ) -> Result<Vec<u8>, AiError> {
        if bgr.len() != rgb_for_detection.len() {
            return Err(AiError::Inference("RGB/BGR image buffers differ in size".into()));
        }
        let (mask, boxes) = self.build_skin_mask(rgb_for_detection, width, height)?;
        self.retouch.retouch(bgr, width, height, &mask, &boxes, strength)
    }
}

fn rgb_image(rgb: &[u8], width: u32, height: u32) -> Result<RgbImage, AiError> {
    let expected = (width as usize).checked_mul(height as usize)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| AiError::Inference("RGB image dimensions overflow".into()))?;
    if width == 0 || height == 0 || rgb.len() != expected {
        return Err(AiError::Inference("expected tightly packed RGB8 image".into()));
    }
    RgbImage::from_raw(width, height, rgb.to_vec())
        .ok_or_else(|| AiError::Inference("could not construct RGB image".into()))
}

fn resize_image(image: &RgbImage, width: u32, height: u32) -> RgbImage {
    imageops::resize(image, width, height, FilterType::CatmullRom)
}

fn crop_replicate(rgb: &[u8], width: u32, height: u32, crop: crate::FaceCropRect) -> Vec<u8> {
    let crop_width = (crop.x1 - crop.x0) as usize;
    let crop_height = (crop.y1 - crop.y0) as usize;
    let mut output = vec![0u8; crop_width * crop_height * 3];
    for y in 0..crop_height {
        let sy = (crop.y0 + y as i32).clamp(0, height as i32 - 1) as usize;
        for x in 0..crop_width {
            let sx = (crop.x0 + x as i32).clamp(0, width as i32 - 1) as usize;
            let src = (sy * width as usize + sx) * 3;
            let dst = (y * crop_width + x) * 3;
            output[dst..dst + 3].copy_from_slice(&rgb[src..src + 3]);
        }
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AiError, LabelMap, NormalizedPoint};

    struct FakeLandmarker;
    impl FaceLandmarker for FakeLandmarker {
        fn detect(&self, _rgb: &[u8], _width: u32, _height: u32) -> Result<Vec<FaceLandmarks>, AiError> {
            let mut points = vec![NormalizedPoint { x: 0.25, y: 0.25, z: None }; 478];
            points[1] = NormalizedPoint { x: 0.75, y: 0.75, z: None };
            Ok(vec![FaceLandmarks { points }])
        }
    }
    struct FakeParser;
    impl FaceParser for FakeParser {
        fn parse(&self, _rgb: &[u8], _width: u32, _height: u32) -> Result<LabelMap, AiError> {
            LabelMap::new(512, 512, vec![1; 512 * 512]).map_err(AiError::from)
        }
    }
    struct FakeRetouch;
    impl RetouchEngine for FakeRetouch {
        fn retouch(&self, bgr: &[u8], _width: u32, _height: u32, _mask: &[u8],
            _boxes: &[FaceBox], _strength: f32) -> Result<Vec<u8>, AiError> {
            Ok(bgr.to_vec())
        }
    }

    #[test]
    fn complete_mask_pipeline_builds_face_box_and_nonempty_skin_mask() {
        let pipeline = PortraitAiPipeline::new(
            Box::new(FakeLandmarker), Box::new(FakeParser), Box::new(FakeRetouch),
        );
        let rgb = vec![128u8; 256 * 256 * 3];
        let (mask, boxes) = pipeline.build_skin_mask(&rgb, 256, 256).unwrap();
        assert_eq!(boxes.len(), 1);
        assert!(mask.iter().any(|&v| v > 0));
    }
}
