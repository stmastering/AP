use base64::{engine::general_purpose::STANDARD as BASE64, Engine as _};
use humanpro_imaging::{decode_path, PixelBuffer};
use humanpro_raw::{RawDecoder, RawOutputProfile, RawlerDecoder};
use image::{DynamicImage, ImageFormat};
use serde::Serialize;
use std::{io::Cursor, path::PathBuf};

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
    file_name: String,
    width: u32,
    height: u32,
    format: String,
    preview_data_url: String,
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
async fn open_image_path(path: String) -> Result<OpenImageResponse, String> {
    tauri::async_runtime::spawn_blocking(move || decode_preview(path))
        .await
        .map_err(|error| format!("Image worker failed: {error}"))?
}

fn decode_preview(path: String) -> Result<OpenImageResponse, String> {
    let source = PathBuf::from(&path);
    let extension = source
        .extension()
        .and_then(|value| value.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();

    let pixels = if is_raw_extension(&extension) {
        RawlerDecoder
            .decode(&source, RawOutputProfile::Srgb)
            .map_err(|error| error.to_string())?
    } else {
        decode_path(&source)
            .map_err(|error| error.to_string())?
            .pixels
    };

    encode_preview(&source, pixels)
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

fn encode_preview(path: &std::path::Path, pixels: PixelBuffer) -> Result<OpenImageResponse, String> {
    let width = pixels.width;
    let height = pixels.height;
    if pixels.channels != 3 {
        return Err("Only RGB images are supported by the preview bridge".into());
    }
    let rgb = image::RgbImage::from_raw(width, height, pixels.data)
        .ok_or_else(|| "Decoded pixel buffer has an invalid shape".to_string())?;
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
        .invoke_handler(tauri::generate_handler![app_info, open_image_path])
        .run(tauri::generate_context!())
        .expect("error while running HumanPro");
}
