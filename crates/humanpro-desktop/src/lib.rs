use base64::{engine::general_purpose::STANDARD as BASE64, Engine as _};
use humanpro_imaging::{decode_path, LinearPixelBuffer};
use humanpro_raw::{RawDecoder, RawOutputProfile, RawlerDecoder};
use image::{DynamicImage, ImageFormat};
use serde::Serialize;
use std::{
    collections::HashMap,
    io::Cursor,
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

    #[cfg(test)]
    fn get(&self, id: u64) -> Option<Arc<LinearPixelBuffer>> {
        self.images.lock().ok()?.get(&id).cloned()
    }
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

fn decode_image(path: String) -> Result<(OpenImageResponse, LinearPixelBuffer), String> {
    let source = PathBuf::from(&path);
    let extension = source
        .extension()
        .and_then(|value| value.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();

    // Keep the application boundary in linear light. RAW must never pass through
    // the legacy RGB8 decoder; raster inputs are explicitly linearized here too.
    let linear = if is_raw_extension(&extension) {
        RawlerDecoder
            .decode_linear(&source, RawOutputProfile::Srgb)
            .map_err(|error| error.to_string())?
    } else {
        let decoded = decode_path(&source).map_err(|error| error.to_string())?;
        LinearPixelBuffer::from_srgb8(&decoded.pixels)
            .map_err(|error| format!("Could not convert raster image to linear working space: {error}"))?
    };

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

fn encode_preview(path: &std::path::Path, linear: &LinearPixelBuffer) -> Result<OpenImageResponse, String> {
    let width = linear.width;
    let height = linear.height;
    if linear.channels != 3 {
        return Err("Only RGB images are supported by the preview bridge".into());
    }
    // This is the explicit display boundary. The develop pipeline will consume
    // LinearPixelBuffer directly; only this PNG preview is quantized to sRGB8.
    let pixels = linear.to_srgb8().map_err(|error| error.to_string())?;
    let rgb = image::RgbImage::from_raw(width, height, pixels.data)
        .ok_or_else(|| "Converted preview buffer has an invalid shape".to_string())?;
    let preview = DynamicImage::ImageRgb8(rgb).thumbnail(1600, 1600);
    let mut output = Cursor::new(Vec::new());
    preview
        .write_to(&mut output, ImageFormat::Png)
        .map_err(|error| format!("Could not encode preview: {error}"))?;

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
        preview_data_url: format!("data:image/png;base64,{}", BASE64.encode(output.into_inner())),
    })
}

pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(DocumentStore::default())
        .invoke_handler(tauri::generate_handler![app_info, open_image_path, close_image_document])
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
        assert!(documents.get(id).is_none());
        assert!(!documents.close(id).unwrap());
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
