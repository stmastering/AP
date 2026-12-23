use base64::{engine::general_purpose::STANDARD as BASE64, Engine as _};
use humanpro_imaging::{decode_path, LinearPixelBuffer};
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

    encode_preview(&source, linear)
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

fn encode_preview(path: &std::path::Path, linear: LinearPixelBuffer) -> Result<OpenImageResponse, String> {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preview_encoding_is_an_explicit_linear_to_srgb_boundary() {
        let linear = LinearPixelBuffer::new(1, 1, 3, vec![1.5, 0.25, -0.1]).unwrap();
        let response = encode_preview(std::path::Path::new("fixture.raw"), linear.clone())
            .expect("linear pixels should encode as an sRGB PNG preview");

        assert_eq!((response.width, response.height), (1, 1));
        assert!(response.preview_data_url.starts_with("data:image/png;base64,"));
        // The source working buffer remains HDR-capable; only the generated
        // preview is quantized to the display range.
        assert_eq!(linear.data, vec![1.5, 0.25, -0.1]);
    }
}
