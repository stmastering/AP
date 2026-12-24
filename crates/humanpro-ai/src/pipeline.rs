//! End-to-end orchestration for face detection, BiSeNet skin masks and ABPN retouch.
use crate::{
    build_face_skin_mask, composite_face_mask, deduplicate_faces, detection_plan,
    map_tile_landmarks, segmentation_crop, AiError, DetectionPass, FaceBox, FaceMaskContext, TileTransform,
    FaceLandmarker, FaceLandmarks, FaceParser, RetouchEngine, RetouchRequest,
    FACE_DEDUP_IOU, MAX_DETECTION_FRAME_DIMENSION, MAX_FACE_COUNT, SMALL_FACE_UPSCALE, FACE_TILE_SIZE,
};
use image::{imageops, RgbImage};
#[cfg(feature = "full-ai-runtime")]
use std::path::Path;
#[cfg(feature = "full-ai-runtime")]
use humanpro_models::{ModelAssetId, ModelBundle};

pub struct PortraitAiPipeline {
    landmarker: Box<dyn FaceLandmarker>,
    secondary_landmarker: Option<Box<dyn FaceLandmarker>>,
    parser: Box<dyn FaceParser>,
    retouch: Box<dyn RetouchEngine>,
}

impl PortraitAiPipeline {
    /// Construct the complete production AI stack from the verified offline model bundle.
    #[cfg(feature = "full-ai-runtime")]
    pub fn load_from_runtime_dir(
        bundle: &ModelBundle,
        runtime_directory: impl AsRef<Path>,
    ) -> Result<Self, AiError> {
        let runtimes = crate::runtime::RuntimeLibraries::from_dir(runtime_directory)?;
        Self::load_from_bundle(bundle, &runtimes.mediapipe, &runtimes.onnx_runtime)
    }

    /// Discover a complete runtime bundle using HUMANPRO_RUNTIME_DIR or the app directory.
    #[cfg(feature = "full-ai-runtime")]
    pub fn load_from_discovered_runtimes(bundle: &ModelBundle) -> Result<Self, AiError> {
        let runtimes = crate::runtime::RuntimeLibraries::discover()?;
        Self::load_from_bundle(bundle, &runtimes.mediapipe, &runtimes.onnx_runtime)
    }

    /// Standalone loader. Initializes ONNX Runtime from the supplied DLL.
    /// An integrated host should call `load_from_bundle_with_environment`
    /// and pass its already initialized process-wide environment instead.
    pub fn load_from_bundle(
        bundle: &ModelBundle,
        mediapipe_library: impl AsRef<Path>,
        onnx_runtime_library: impl AsRef<Path>,
    ) -> Result<Self, AiError> {
        let environment = ort::init_from(onnx_runtime_library)
            .map_err(|e| AiError::ModelUnavailable(format!("ONNX Runtime DLL: {e}")))?
            .with_name("HumanPro")
            .with_telemetry(false)
            .build()
            .map_err(|e| AiError::ModelUnavailable(format!("ONNX Runtime environment: {e}")))?;
        Self::load_from_bundle_with_environment(bundle, mediapipe_library, &environment)
    }

    /// Integrated loader for a host such as RapidRAW that owns the single
    /// ONNX Runtime environment for the entire process.
    pub fn load_from_bundle_with_environment(
        bundle: &ModelBundle,
        mediapipe_library: impl AsRef<Path>,
        environment: &ort::environment::Environment,
    ) -> Result<Self, AiError> {
        let parser = crate::onnx_adapter::OnnxBiSeNetParser::load_with_environment(
            bundle.path(ModelAssetId::FaceParsing), environment,
        )?;
        let landmarker = crate::mediapipe_adapter::MediaPipeFaceLandmarker::load_with_runtime(
            bundle.path(ModelAssetId::FaceLandmarker), mediapipe_library,
        )?;
        let retouch = crate::litert_adapter::LiteRtAbpnRetouchEngine::load(
            bundle.path(ModelAssetId::AbpnSmooth),
            bundle.path(ModelAssetId::AbpnBlemish),
        )?;
        // AP's reference pipeline uses MediaPipe's dense mesh for both mask
        // geometry and ABPN face crops. SCRFD returns boxes only and must not
        // be promoted to synthetic landmarks.
        Ok(Self::new(Box::new(landmarker), Box::new(parser), Box::new(retouch)))
    }

    pub fn new(
        landmarker: Box<dyn FaceLandmarker>,
        parser: Box<dyn FaceParser>,
        retouch: Box<dyn RetouchEngine>,
    ) -> Self {
        Self { landmarker, secondary_landmarker: None, parser, retouch }
    }

    pub fn new_with_secondary(
        landmarker: Box<dyn FaceLandmarker>, secondary_landmarker: Option<Box<dyn FaceLandmarker>>,
        parser: Box<dyn FaceParser>, retouch: Box<dyn RetouchEngine>,
    ) -> Self {
        Self { landmarker, secondary_landmarker, parser, retouch }
    }

    /// Detect unique faces in an RGB8 image, including small faces recovered from enlarged tiles.
    pub fn detect_faces(
        &self, rgb: &[u8], width: u32, height: u32,
    ) -> Result<Vec<FaceLandmarks>, AiError> {
        let frame = rgb_image(rgb, width, height)?;
        let max_dim = width.max(height);
        let (frame, frame_width, frame_height) = if max_dim > MAX_DETECTION_FRAME_DIMENSION {
            let scale = MAX_DETECTION_FRAME_DIMENSION as f32 / max_dim as f32;
            let w = (width as f32 * scale).round_ties_even().max(1.0) as u32;
            let h = (height as f32 * scale).round_ties_even().max(1.0) as u32;
            (resize_image_area(&frame, w, h), w, h)
        } else {
            (frame, width, height)
        };

        let mut candidates: Vec<FaceLandmarks> = self.landmarker
            .detect(frame.as_raw(), frame_width, frame_height)?
            .into_iter()
            .filter(FaceLandmarks::is_mediapipe_face)
            .collect();
        if let Some(detector) = self.secondary_landmarker.as_ref() {
            candidates.extend(
                detector.detect(frame.as_raw(), frame_width, frame_height)?
                    .into_iter()
                    .filter(FaceLandmarks::is_mediapipe_face),
            );
        }
        // Expensive enlarged passes are only needed when the full-frame pass found no
        // faces or at least one face is small enough to be at risk of being missed.
        let needs_small_face_recovery = candidates.is_empty() || candidates.iter().any(|face| {
            face.bounds().is_some_and(|bounds| {
                (bounds.right - bounds.left) * (frame_width as f32) < 0.075 * FACE_TILE_SIZE as f32
                    || (bounds.bottom - bounds.top) * (frame_height as f32) < 0.075 * FACE_TILE_SIZE as f32
            })
        });
        if needs_small_face_recovery {
            for pass in detection_plan(frame_width, frame_height).into_iter().skip(1) {
                match pass {
                    DetectionPass::SmallFaceRecovery => {
                        let w = frame_width.saturating_mul(SMALL_FACE_UPSCALE as u32);
                        let h = frame_height.saturating_mul(SMALL_FACE_UPSCALE as u32);
                        let enlarged = resize_image_cubic(&frame, w, h);
                        candidates.extend(
                            self.landmarker.detect(enlarged.as_raw(), w, h)?
                                .into_iter()
                                .filter(FaceLandmarks::is_mediapipe_face),
                        );
                    }
                    DetectionPass::Tile { x, y, width: tile_width, height: tile_height } => {
                        let tile = imageops::crop_imm(&frame, x, y, tile_width, tile_height).to_image();
                        let enlarged_width = tile_width.saturating_mul(SMALL_FACE_UPSCALE as u32);
                        let enlarged_height = tile_height.saturating_mul(SMALL_FACE_UPSCALE as u32);
                        let enlarged = resize_image_cubic(&tile, enlarged_width, enlarged_height);
                        let found = self.landmarker.detect(enlarged.as_raw(), enlarged_width, enlarged_height)?;
                        for face in found.into_iter().filter(FaceLandmarks::is_mediapipe_face) {
                            candidates.push(map_tile_landmarks(&face.points, TileTransform {
                                tile_x: x, tile_y: y, tile_width, tile_height,
                                source_scale: SMALL_FACE_UPSCALE, frame_width, frame_height,
                            })?);
                        }
                    }
                    DetectionPass::FullFrame => {}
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
            // Keep the raw landmark bounds for crop geometry. The stable Python
            // FaceMasker builds its square crop before clipping it to the image;
            // clamping first shifts and shrinks masks for faces near frame edges.
            let crop_bounds = FaceBox {
                left: bounds.left * width as f32,
                top: bounds.top * height as f32,
                right: bounds.right * width as f32,
                bottom: bounds.bottom * height as f32,
            };
            let pixel_bounds = bounds.to_pixels(width, height);
            boxes.push(pixel_bounds);
            let crop = segmentation_crop(crop_bounds);
            let crop_rgb = crop_replicate(rgb, width, height, crop);
            let crop_mask = build_face_skin_mask(
                self.parser.as_ref(), &crop_rgb, landmarks,
                FaceMaskContext { image_width: width, image_height: height, crop },
            )?;
            composite_face_mask(&mut canvas, width, height, crop, &crop_mask)?;
        }
        Ok((canvas, boxes))
    }

    /// Apply retouching with a previously generated mask so the UI can display
    /// exactly the same mask that was used for the AI result.
    pub fn retouch_with_mask(
        &self, bgr: &[u8], mask: &[u8], boxes: &[FaceBox], width: u32, height: u32,
        strength: f32,
    ) -> Result<Vec<u8>, AiError> {
        let expected = (width as usize).checked_mul(height as usize)
            .ok_or_else(|| AiError::Inference("image dimensions overflow".into()))?;
        if bgr.len() != expected * 3 || mask.len() != expected {
            return Err(AiError::Inference("retouch image and mask dimensions differ".into()));
        }
        self.retouch.retouch(RetouchRequest { bgr, width, height, face_mask: mask, face_boxes: boxes, strength })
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
        self.retouch.retouch(RetouchRequest { bgr, width, height, face_mask: &mask, face_boxes: &boxes, strength })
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

fn resize_image_cubic(image: &RgbImage, width: u32, height: u32) -> RgbImage {
    let source = image.as_raw();
    let (sw, sh) = (image.width() as usize, image.height() as usize);
    let (dw, dh) = (width as usize, height as usize);
    let mut output = vec![0u8; dw * dh * 3];
    for y in 0..dh {
        let fy = ((y as f64 + 0.5) * (sh as f64 / dh as f64) - 0.5) as f32;
        let by = fy.floor() as isize;
        let beta = cubic_coefficients(fy - by as f32);
        for x in 0..dw {
            let fx = ((x as f64 + 0.5) * (sw as f64 / dw as f64) - 0.5) as f32;
            let bx = fx.floor() as isize;
            let alpha = cubic_coefficients(fx - bx as f32);
            let mut horizontal = [[0i32; 3]; 4];
            for (ky, row) in horizontal.iter_mut().enumerate() {
                let iy = (by + ky as isize - 1).clamp(0, sh as isize - 1) as usize;
                for (kx, &weight) in alpha.iter().enumerate() {
                    let ix = (bx + kx as isize - 1).clamp(0, sw as isize - 1) as usize;
                    let index = (iy * sw + ix) * 3;
                    for channel in 0..3 {
                        row[channel] += i32::from(source[index + channel]) * weight;
                    }
                }
            }
            let index = (y * dw + x) * 3;
            for channel in 0..3 {
                let value = (0..4).map(|ky| horizontal[ky][channel] * beta[ky]).sum::<i32>();
                output[index + channel] = ((value + (1 << 21)) >> 22).clamp(0, 255) as u8;
            }
        }
    }
    RgbImage::from_raw(width, height, output).expect("resized RGB dimensions are valid")
}

fn cubic_coefficients(frac: f32) -> [i32; 4] {
    let a = -0.75f32;
    let one_minus = 1.0 - frac;
    let c0 = ((a * (frac + 1.0) - 5.0 * a) * (frac + 1.0) + 8.0 * a)
        * (frac + 1.0)
        - 4.0 * a;
    let c1 = ((a + 2.0) * frac - (a + 3.0)) * frac * frac + 1.0;
    let c2 = ((a + 2.0) * one_minus - (a + 3.0)) * one_minus * one_minus + 1.0;
    let c3 = 1.0 - c0 - c1 - c2;
    [c0, c1, c2, c3].map(|value| (value * 2048.0).round_ties_even() as i32)
}

fn resize_image_area(image: &RgbImage, width: u32, height: u32) -> RgbImage {
    let (sw, sh) = (image.width() as usize, image.height() as usize);
    let (dw, dh) = (width as usize, height as usize);
    if sw <= dw && sh <= dh { return resize_image_cubic(image, width, height); }
    let sx = sw as f32 / dw as f32;
    let sy = sh as f32 / dh as f32;
    let source = image.as_raw();
    let mut output = vec![0u8; dw * dh * 3];
    for y in 0..dh {
        let y0 = y as f32 * sy;
        let y1 = (y + 1) as f32 * sy;
        for x in 0..dw {
            let x0 = x as f32 * sx;
            let x1 = (x + 1) as f32 * sx;
            let mut sums = [0.0f32; 3];
            let mut total = 0.0f32;
            for iy in y0.floor() as usize..(y1.ceil() as usize).min(sh) {
                let wy = (y1.min((iy + 1) as f32) - y0.max(iy as f32)).max(0.0);
                for ix in x0.floor() as usize..(x1.ceil() as usize).min(sw) {
                    let wx = (x1.min((ix + 1) as f32) - x0.max(ix as f32)).max(0.0);
                    let weight = wx * wy;
                    let index = (iy * sw + ix) * 3;
                    for channel in 0..3 { sums[channel] += source[index + channel] as f32 * weight; }
                    total += weight;
                }
            }
            let index = (y * dw + x) * 3;
            for channel in 0..3 {
                output[index + channel] = (sums[channel] / total.max(1e-8))
                    .round_ties_even().clamp(0.0, 255.0) as u8;
            }
        }
    }
    RgbImage::from_raw(width, height, output).expect("resized RGB dimensions are valid")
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
            Ok(vec![FaceLandmarks { points, bounds_override: None }])
        }
    }
    struct BoxOnlyDetector;
    impl FaceLandmarker for BoxOnlyDetector {
        fn detect(&self, _rgb: &[u8], _width: u32, _height: u32) -> Result<Vec<FaceLandmarks>, AiError> {
            Ok(vec![FaceLandmarks {
                points: Vec::new(),
                bounds_override: Some(FaceBox { left: 0.1, top: 0.1, right: 0.9, bottom: 0.9 }),
            }])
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
        fn retouch(&self, request: RetouchRequest<'_>) -> Result<Vec<u8>, AiError> {
            Ok(request.bgr.to_vec())
        }
    }

    #[test]
    fn detector_resamplers_preserve_constant_rgb() {
        let image = RgbImage::from_pixel(32, 24, image::Rgb([17, 91, 203]));
        let small = resize_image_area(&image, 16, 12);
        let large = resize_image_cubic(&small, 64, 48);
        assert!(small.pixels().all(|p| p.0 == [17, 91, 203]));
        assert!(large.pixels().all(|p| p.0 == [17, 91, 203]));
    }

    #[test]
    fn detector_cubic_resampler_matches_opencv_golden_fixture() {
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
        let image = RgbImage::from_raw(4, 3, source).unwrap();
        let expected: [u8; 105] = [
            0,0,5, 14,5,16, 43,13,33, 72,21,51, 100,28,68, 129,37,86, 147,41,97,
            4,25,20, 22,30,31, 51,38,49, 80,46,66, 108,54,84, 137,62,102, 155,67,113,
            17,67,45, 35,72,56, 64,80,74, 92,88,92, 121,95,109, 150,103,127, 168,108,138,
            30,109,70, 48,113,81, 77,121,99, 106,129,117, 134,137,134, 163,145,152, 181,150,163,
            38,134,86, 56,138,97, 85,146,114, 113,154,132, 142,162,149, 171,170,167, 189,175,179
        ];
        let actual = resize_image_cubic(&image, 7, 5);
        let max_difference = actual.as_raw().iter().zip(expected).map(|(&a, b)| a.abs_diff(b)).max().unwrap_or(0);
        assert!(max_difference <= 1, "INTER_CUBIC differs from OpenCV by {max_difference} levels");
    }

    #[test]
    fn box_only_detector_results_are_not_used_as_face_meshes() {
        let pipeline = PortraitAiPipeline::new_with_secondary(
            Box::new(FakeLandmarker),
            Some(Box::new(BoxOnlyDetector)),
            Box::new(FakeParser),
            Box::new(FakeRetouch),
        );
        let rgb = vec![128u8; 256 * 256 * 3];
        let faces = pipeline.detect_faces(&rgb, 256, 256).unwrap();
        assert_eq!(faces.len(), 1);
        assert!(faces.iter().all(FaceLandmarks::is_mediapipe_face));
        assert!(faces.iter().all(|face| face.points.len() == 478));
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
