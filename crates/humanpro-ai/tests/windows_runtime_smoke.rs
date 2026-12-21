#![cfg(windows)]

//! Real native inference smoke test for the packaged Windows AI runtime and models.
//! Run explicitly with --ignored from CI after setting HUMANPRO_MODEL_DIR,
//! HUMANPRO_RUNTIME_DIR, and PATH to the staged runtime directory.

use humanpro_ai::{
    FaceBox, FaceLandmarker, FaceParser, RetouchEngine, RetouchRequest,
    litert_adapter::LiteRtAbpnRetouchEngine,
    mediapipe_adapter::MediaPipeFaceLandmarker,
    onnx_adapter::OnnxBiSeNetParser,
};
use humanpro_models::ModelBundle;
use std::path::PathBuf;

#[test]
#[ignore = "requires staged Windows native DLLs and verified production models"]
fn packaged_models_and_native_runtimes_execute_real_inference() {
    let model_dir = PathBuf::from(std::env::var("HUMANPRO_MODEL_DIR").expect("HUMANPRO_MODEL_DIR"));
    let runtime_dir = PathBuf::from(std::env::var("HUMANPRO_RUNTIME_DIR").expect("HUMANPRO_RUNTIME_DIR"));
    let bundle = ModelBundle::from_directory(&model_dir).expect("verify complete model bundle");
    bundle.verify().expect("verify model hashes");

    let face = MediaPipeFaceLandmarker::load_with_runtime(
        bundle.path(humanpro_models::ModelAssetId::FaceLandmarker),
        runtime_dir.join("libmediapipe.dll"),
    ).expect("initialize MediaPipe with packaged face model");

    // A deterministic textured frame is sufficient to exercise the native
    // MediaPipe inference path; a detected face is not required for this check.
    let width = 256u32;
    let height = 256u32;
    let mut rgb = vec![0u8; width as usize * height as usize * 3];
    for y in 0..height as usize {
        for x in 0..width as usize {
            let i = (y * width as usize + x) * 3;
            rgb[i] = ((x * 13 + y * 7) & 255) as u8;
            rgb[i + 1] = ((x * 3 + y * 17) & 255) as u8;
            rgb[i + 2] = ((x * 19 + y * 5) & 255) as u8;
        }
    }
    let _ = face.detect(&rgb, width, height).expect("execute MediaPipe inference");

    let parser = OnnxBiSeNetParser::load_with_runtime(
        bundle.path(humanpro_models::ModelAssetId::FaceParsing),
        runtime_dir.join("onnxruntime.dll"),
    ).expect("initialize ONNX Runtime with BiSeNet model");
    let labels = parser.parse(&rgb, width, height).expect("execute BiSeNet inference");
    assert_eq!((labels.width, labels.height), (512, 512));

    let retouch = LiteRtAbpnRetouchEngine::load(
        bundle.path(humanpro_models::ModelAssetId::AbpnSmooth),
        bundle.path(humanpro_models::ModelAssetId::AbpnBlemish),
    ).expect("initialize both LiteRT ABPN models");
    let (rgb_pixels, _) = rgb.as_chunks::<3>();
    let bgr: Vec<u8> = rgb_pixels.iter().flat_map(|p| [p[2], p[1], p[0]]).collect();
    let mask = vec![255u8; width as usize * height as usize];
    let face_boxes = [FaceBox { left: 64.0, top: 48.0, right: 192.0, bottom: 208.0 }];
    let output = retouch.retouch(RetouchRequest {
        bgr: &bgr,
        width,
        height,
        face_mask: &mask,
        face_boxes: &face_boxes,
        strength: 0.75,
    }).expect("execute ABPN smoothing and blemish inference");
    assert_eq!(output.len(), bgr.len(), "retouch output must preserve image dimensions");
}
