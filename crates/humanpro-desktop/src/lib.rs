use base64::{engine::general_purpose::STANDARD as BASE64, Engine as _};
use humanpro_imaging::{decode_path, linear_rec2020_to_srgb, linear_srgb_to_rec2020, LinearPixelBuffer};
use humanpro_raw::{RawDecoder, RawOutputProfile, RawlerDecoder};
use image::{DynamicImage, ImageFormat};
use serde::{Deserialize, Serialize};
use std::{
    collections::HashMap,
    io::{Cursor, Write},
    path::PathBuf,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Mutex,
    },
};
use tauri::State;

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct AppInfo {
    name: &'static str,
    version: &'static str,
    frontend: &'static str,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct OpenImageResponse {
    document_id: u64,
    file_name: String,
    width: u32,
    height: u32,
    format: String,
    preview_data_url: String,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct PreviewUpdateResponse {
    preview_data_url: String,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct UiSmokeImageReady {
    shell: bool,
    inspector: bool,
    width: f64,
    height: f64,
    image_width: u32,
    image_height: u32,
    exposure_ev: f32,
    preview_changed: bool,
}

/// App-lifetime document storage. IPC returns bounded previews and IDs, never full frames.
#[derive(Default)]
struct DocumentStore {
    next_id: AtomicU64,
    images: Mutex<HashMap<u64, Arc<LinearPixelBuffer>>>,
}

impl DocumentStore {
    fn insert(&self, pixels: LinearPixelBuffer) -> Result<u64, String> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed).saturating_add(1);
        let mut images = self.images.lock().map_err(|_| "Document store is unavailable".to_string())?;
        images.insert(id, Arc::new(pixels));
        Ok(id)
    }

    fn close(&self, id: u64) -> Result<bool, String> {
        let mut images = self.images.lock().map_err(|_| "Document store is unavailable".to_string())?;
        Ok(images.remove(&id).is_some())
    }

    fn get(&self, id: u64) -> Result<Arc<LinearPixelBuffer>, String> {
        self.images
            .lock()
            .map_err(|_| "Document store is unavailable".to_string())?
            .get(&id)
            .cloned()
            .ok_or_else(|| format!("Image document {id} is no longer open"))
    }
}

#[tauri::command]
fn frontend_ready() -> Result<(), String> {
    let marker = std::env::current_dir()
        .map_err(|error| format!("Could not resolve application directory: {error}"))?
        .join(format!("HumanPro-frontend-ready-{}.txt", std::process::id()));
    std::fs::write(&marker, "React frontend mounted; Tauri IPC is available")
        .map_err(|error| format!("Could not write frontend startup marker: {error}"))
}

#[tauri::command]
fn ui_smoke_fixture_path() -> Option<String> {
    std::env::var_os("HUMANPRO_UI_SMOKE_REPORT")?;
    let path = PathBuf::from(std::env::var_os("HUMANPRO_RAW_TEST_IMAGE")?);
    path.is_file().then(|| path.to_string_lossy().into_owned())
}

#[tauri::command]
fn ui_smoke_image_ready(report: UiSmokeImageReady) -> Result<(), String> {
    std::env::var_os("HUMANPRO_UI_SMOKE_REPORT")
        .ok_or_else(|| "UI smoke reporting is disabled".to_string())?;
    if !report.shell || !report.inspector || report.width < 900.0 || report.height < 600.0
        || report.image_width == 0 || report.image_height == 0
        || (report.exposure_ev - 0.5).abs() > 0.001 || !report.preview_changed
    {
        return Err(format!(
            "UI smoke validation failed (shell={}, inspector={}, window={}x{}, image={}x{}, exposure={}, changed={})",
            report.shell, report.inspector, report.width, report.height,
            report.image_width, report.image_height, report.exposure_ev, report.preview_changed
        ));
    }
    let report_path = std::env::var_os("HUMANPRO_UI_SMOKE_REPORT")
        .ok_or_else(|| "UI smoke report path is missing".to_string())?;
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(report_path)
        .map_err(|error| format!("Could not open UI smoke report: {error}"))?;
    writeln!(
        file,
        "ui-ready=true\nshell=true\ninspector=true\nworkspace={}x{}\nui-image-ready=true\nimage-width={}\nimage-height={}\nexposure-ev={}\nexposure-preview-changed={}",
        report.width, report.height, report.image_width, report.image_height,
        report.exposure_ev, report.preview_changed
    )
    .map_err(|error| format!("Could not write UI smoke report: {error}"))
}

#[tauri::command]
fn app_info() -> AppInfo {
    AppInfo {
        name: "HumanPro",
        version: env!("CARGO_PKG_VERSION"),
        frontend: "React + TypeScript",
    }
}

#[tauri::command]
async fn open_image_path(
    path: String,
    documents: State<'_, DocumentStore>,
) -> Result<OpenImageResponse, String> {
    let (mut response, pixels) = tauri::async_runtime::spawn_blocking(move || decode_image(path))
        .await
        .map_err(|error| format!("Image worker failed: {error}"))??;
    response.document_id = documents.insert(pixels)?;
    Ok(response)
}

#[tauri::command]
fn close_image_document(document_id: u64, documents: State<'_, DocumentStore>) -> Result<bool, String> {
    documents.close(document_id)
}

#[tauri::command]
async fn render_image_preview(
    document_id: u64,
    exposure_ev: f32,
    documents: State<'_, DocumentStore>,
) -> Result<PreviewUpdateResponse, String> {
    let source = documents.get(document_id)?;
    let preview_data_url = tauri::async_runtime::spawn_blocking(move || {
        let exposed = apply_linear_exposure(&source, exposure_ev)?;
        encode_preview_data_url(&exposed)
    })
    .await
    .map_err(|error| format!("Preview worker failed: {error}"))??;

    Ok(PreviewUpdateResponse { preview_data_url })
}

fn apply_linear_exposure(
    source: &LinearPixelBuffer,
    exposure_ev: f32,
) -> Result<LinearPixelBuffer, String> {
    if !exposure_ev.is_finite() {
        return Err("Exposure must be a finite EV value".into());
    }
    let gain = 2.0_f32.powf(exposure_ev.clamp(-20.0, 20.0));
    // Exposure is a color operation: preserve alpha unchanged for RGBA buffers.
    let mut data = Vec::with_capacity(source.data.len());
    for pixel in source.data.chunks_exact(source.channels as usize) {
        data.extend(pixel[..3].iter().map(|sample| sample * gain));
        if source.channels == 4 {
            data.push(pixel[3]);
        }
    }
    LinearPixelBuffer::new(source.width, source.height, source.channels, data)
        .map_err(|error| format!("Linear exposure produced an invalid image: {error}"))
}


fn decode_image(path: String) -> Result<(OpenImageResponse, LinearPixelBuffer), String> {
    let source = PathBuf::from(&path);
    let extension = source
        .extension()
        .and_then(|value| value.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();

    // Keep the application boundary in linear light. RAW must never pass through
    // the legacy RGB8 decoder; raster inputs are explicitly linearized here too.
    // Decode into linear sRGB, then move once into the editor's D65 Rec.2020
    // working space. The document store therefore has one explicit color-space contract.
    let linear_srgb = if is_raw_extension(&extension) {
        RawlerDecoder
            .decode_linear(&source, RawOutputProfile::Srgb)
            .map_err(|error| error.to_string())?
    } else {
        let decoded = decode_path(&source).map_err(|error| error.to_string())?;
        LinearPixelBuffer::from_srgb8(&decoded.pixels)
            .map_err(|error| format!("Could not convert raster image to linear working space: {error}"))?
    };
    let linear = linear_srgb_to_rec2020(&linear_srgb)
        .map_err(|error| format!("Could not convert source pixels to Rec.2020 working space: {error}"))?;

    let response = encode_preview(&source, &linear)?;
    Ok((response, linear))
}

fn is_raw_extension(extension: &str) -> bool {
    matches!(
        extension,
        "3fr" | "ari" | "arw" | "bay" | "crw" | "cr2" | "cr3" | "cap" | "dcs"
            | "dcr" | "dng" | "drf" | "eip" | "erf" | "fff" | "gpr" | "iiq"
            | "k25" | "kdc" | "mdc" | "mef" | "mos" | "mrw" | "nef" | "nrw"
            | "obm" | "orf" | "pef" | "ptx" | "pxn" | "r3d" | "raf" | "raw"
            | "rwl" | "rw2" | "rwz" | "sr2" | "srf" | "srw" | "x3f"
    )
}

fn encode_preview_data_url(linear: &LinearPixelBuffer) -> Result<String, String> {
    if linear.channels != 3 {
        return Err("Only RGB images are supported by the preview bridge".into());
    }
    // This is the explicit display boundary. The document source remains linear;
    // only this bounded PNG preview is converted to sRGB8 and quantized.
    let display_linear = linear_rec2020_to_srgb(linear)
        .map_err(|error| format!("Could not convert Rec.2020 working pixels to display sRGB: {error}"))?;
    let pixels = display_linear.to_srgb8().map_err(|error| error.to_string())?;
    let rgb = image::RgbImage::from_raw(linear.width, linear.height, pixels.data)
        .ok_or_else(|| "Converted preview buffer has an invalid shape".to_string())?;
    let preview = DynamicImage::ImageRgb8(rgb).thumbnail(1600, 1600);
    let mut output = Cursor::new(Vec::new());
    preview
        .write_to(&mut output, ImageFormat::Png)
        .map_err(|error| format!("Could not encode preview: {error}"))?;

    Ok(format!("data:image/png;base64,{}", BASE64.encode(output.into_inner())))
}

fn encode_preview(path: &std::path::Path, linear: &LinearPixelBuffer) -> Result<OpenImageResponse, String> {
    let width = linear.width;
    let height = linear.height;
    let preview_data_url = encode_preview_data_url(linear)?;

    let file_name = path
        .file_name()
        .and_then(|value| value.to_str())
        .unwrap_or("Image")
        .to_string();
    let format = path
        .extension()
        .and_then(|value| value.to_str())
        .unwrap_or("unknown")
        .to_ascii_uppercase();

    Ok(OpenImageResponse {
        document_id: 0,
        file_name,
        width,
        height,
        format,
        preview_data_url,
    })
}

pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(DocumentStore::default())
        .invoke_handler(tauri::generate_handler![
            frontend_ready,
            app_info,
            ui_smoke_fixture_path,
            ui_smoke_image_ready,
            open_image_path,
            close_image_document,
            render_image_preview
        ])
        .run(tauri::generate_context!())
        .expect("error while running HumanPro");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn document_store_keeps_linear_pixels_until_closed() {
        let documents = DocumentStore::default();
        let pixels = LinearPixelBuffer::new(1, 1, 3, vec![1.5, 0.25, -0.1]).unwrap();
        let id = documents.insert(pixels).unwrap();

        assert_eq!(documents.get(id).unwrap().data, vec![1.5, 0.25, -0.1]);
        assert!(documents.close(id).unwrap());
        assert!(documents.get(id).is_err());
        assert!(!documents.close(id).unwrap());
    }

    #[test]
    fn linear_exposure_updates_preview_without_mutating_the_document_source() {
        let source = LinearPixelBuffer::new(1, 1, 3, vec![1.5, 0.25, -0.1]).unwrap();
        let exposed = apply_linear_exposure(&source, -1.0)
            .expect("finite exposure should produce a linear preview buffer");

        assert_eq!(exposed.data, vec![0.75, 0.125, -0.05]);
        assert_eq!(source.data, vec![1.5, 0.25, -0.1]);
        assert!(encode_preview_data_url(&exposed)
            .expect("exposed pixels should encode as a display preview")
            .starts_with("data:image/png;base64,"));
    }

    #[test]
    fn linear_exposure_preserves_rgba_alpha() {
        let source = LinearPixelBuffer::new(1, 1, 4, vec![0.5, 0.25, 0.125, 0.4]).unwrap();
        let exposed = apply_linear_exposure(&source, 1.0)
            .expect("finite exposure should preserve a valid RGBA buffer");

        assert_eq!(exposed.data, vec![1.0, 0.5, 0.25, 0.4]);
    }

    #[test]
    fn linear_exposure_rejects_non_finite_values() {
        let source = LinearPixelBuffer::new(1, 1, 3, vec![0.5, 0.5, 0.5]).unwrap();
        assert!(apply_linear_exposure(&source, f32::NAN).is_err());
    }

    #[test]
    fn preview_encoding_is_an_explicit_linear_to_srgb_boundary() {
        let linear = LinearPixelBuffer::new(1, 1, 3, vec![1.5, 0.25, -0.1]).unwrap();
        let response = encode_preview(std::path::Path::new("fixture.raw"), &linear)
            .expect("linear pixels should encode as an sRGB PNG preview");

        assert_eq!((response.width, response.height), (1, 1));
        assert!(response.preview_data_url.starts_with("data:image/png;base64,"));
        // The source working buffer remains HDR-capable; only the generated
        // preview is quantized to the display range.
        assert_eq!(linear.data, vec![1.5, 0.25, -0.1]);
    }
}
