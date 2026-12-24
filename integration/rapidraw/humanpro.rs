//! AP portrait retouch bridge for the RapidRAW host.
use base64::{engine::general_purpose::STANDARD, Engine as _};
use humanpro_ai::PortraitAiPipeline;
use humanpro_models::ModelBundle;
use image::{DynamicImage, ImageFormat, GrayImage, RgbImage};
use serde::Serialize;
use std::{
    io::Cursor,
    sync::{Mutex, OnceLock},
};
use tauri::State;

use crate::{
    ai::models::shared_environment,
    app::state::AppState,
    render::preview::get_cached_full_warped_image,
};

static PIPELINE: OnceLock<Mutex<Option<PortraitAiPipeline>>> = OnceLock::new();

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct HumanProRetouchPreview {
    pub preview_data_url: String,
    pub mask_data_url: String,
    pub face_count: usize,
    pub width: u32,
    pub height: u32,
}

fn encode_png(image: DynamicImage) -> Result<String, String> {
    let mut bytes = Cursor::new(Vec::new());
    image
        .write_to(&mut bytes, ImageFormat::Png)
        .map_err(|error| format!("Could not encode HumanPro preview: {error}"))?;
    Ok(format!("data:image/png;base64,{}", STANDARD.encode(bytes.into_inner())))
}

fn with_pipeline<T>(
    operation: impl FnOnce(&PortraitAiPipeline) -> Result<T, String>,
) -> Result<T, String> {
    let slot = PIPELINE.get_or_init(|| Mutex::new(None));
    let mut guard = slot
        .lock()
        .map_err(|_| "HumanPro pipeline lock was poisoned".to_string())?;
    if guard.is_none() {
        let models = ModelBundle::discover()
            .map_err(|error| format!("HumanPro models are unavailable: {error}"))?;
        let runtimes = humanpro_ai::runtime::RuntimeLibraries::discover()
            .map_err(|error| format!("HumanPro native runtime is unavailable: {error}"))?;
        let environment = shared_environment()
            .map_err(|error| format!("Could not access RapidRAW's ONNX Runtime: {error}"))?;
        let pipeline = PortraitAiPipeline::load_from_bundle_with_environment(
            &models,
            &runtimes.mediapipe,
            environment,
        )
        .map_err(|error| format!("Could not initialize HumanPro portrait AI: {error}"))?;
        *guard = Some(pipeline);
    }
    operation(guard.as_ref().expect("pipeline initialized above"))
}

/// Run AP's MediaPipe + BiSeNet + ABPN portrait pipeline on the current
/// non-destructive editor render. The returned image is a preview only;
/// committing it to RapidRAW's adjustment/export graph is a separate step.
#[tauri::command]
pub async fn humanpro_retouch_preview(
    js_adjustments: serde_json::Value,
    strength: f32,
    state: State<'_, AppState>,
) -> Result<HumanProRetouchPreview, String> {
    if !strength.is_finite() || !(0.0..=1.0).contains(&strength) {
        return Err("Retouch strength must be between 0 and 1".into());
    }
    let source = get_cached_full_warped_image(&state, &js_adjustments)?;
    let width = source.width();
    let height = source.height();
    if width == 0 || height == 0 {
        return Err("The current image has invalid dimensions".into());
    }
    let rgb = source.to_rgb8().into_raw();

    tauri::async_runtime::spawn_blocking(move || {
        with_pipeline(|pipeline| {
            let (mask, boxes) = pipeline
                .build_skin_mask(&rgb, width, height)
                .map_err(|error| format!("HumanPro face-mask generation failed: {error}"))?;
            if boxes.is_empty() {
                return Err("HumanPro did not detect a face in the current image".into());
            }

            let mut bgr = Vec::with_capacity(rgb.len());
            for pixel in rgb.chunks_exact(3) {
                bgr.extend_from_slice(&[pixel[2], pixel[1], pixel[0]]);
            }
            let retouched_bgr = pipeline
                .retouch_with_mask(&bgr, &mask, &boxes, width, height, strength)
                .map_err(|error| format!("HumanPro ABPN retouch failed: {error}"))?;
            let mut retouched_rgb = Vec::with_capacity(retouched_bgr.len());
            for pixel in retouched_bgr.chunks_exact(3) {
                retouched_rgb.extend_from_slice(&[pixel[2], pixel[1], pixel[0]]);
            }
            let preview = RgbImage::from_raw(width, height, retouched_rgb)
                .ok_or_else(|| "HumanPro returned an invalid preview buffer".to_string())?;
            let mask = GrayImage::from_raw(width, height, mask)
                .ok_or_else(|| "HumanPro returned an invalid mask buffer".to_string())?;

            Ok(HumanProRetouchPreview {
                preview_data_url: encode_png(DynamicImage::ImageRgb8(preview))?,
                mask_data_url: encode_png(DynamicImage::ImageLuma8(mask))?,
                face_count: boxes.len(),
                width,
                height,
            })
        })
    })
    .await
    .map_err(|error| format!("HumanPro worker failed: {error}"))?
}
