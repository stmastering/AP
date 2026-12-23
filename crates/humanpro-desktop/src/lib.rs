use base64::{engine::general_purpose::STANDARD as BASE64, Engine as _};
use humanpro_imaging::{decode_path, LinearPixelBuffer};
use humanpro_raw::{RawDecoder, RawOutputProfile, RawlerDecoder};
use image::{DynamicImage, ImageFormat};
use serde::{Deserialize, Serialize};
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

/// Lazily initialized, app-lifetime GPU runtime. A failed GPU probe never prevents startup.
#[derive(Default)]
struct GpuRuntimeStore {
    runtime: Mutex<Option<Arc<humanpro_gpu::GpuRuntime>>>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct GpuRuntimeStatus {
    available: bool,
    adapter_name: Option<String>,
    backend: Option<String>,
    error: Option<String>,
}

#[tauri::command]
async fn gpu_runtime_status(
    runtime: State<'_, GpuRuntimeStore>,
) -> Result<GpuRuntimeStatus, String> {
    if let Some(active) = runtime.runtime.lock().map_err(|_| "GPU runtime state is unavailable".to_string())?.clone() {
        return Ok(GpuRuntimeStatus {
            available: true,
            adapter_name: Some(active.adapter_name().to_string()),
            backend: Some(active.backend().to_string()),
            error: None,
        });
    }

    let initialized = tauri::async_runtime::spawn_blocking(
        humanpro_gpu::GpuRuntime::initialize_blocking,
    )
    .await
    .map_err(|error| format!("GPU initialization worker failed: {error}"))?;

    match initialized {
        Ok(active) => {
            let active = Arc::new(active);
            let adapter_name = active.adapter_name().to_string();
            let backend = active.backend().to_string();
            let mut slot = runtime
                .runtime
                .lock()
                .map_err(|_| "GPU runtime state is unavailable".to_string())?;
            if let Some(existing) = slot.as_ref() {
                return Ok(GpuRuntimeStatus {
                    available: true,
                    adapter_name: Some(existing.adapter_name().to_string()),
                    backend: Some(existing.backend().to_string()),
                    error: None,
                });
            }
            *slot = Some(active);
            Ok(GpuRuntimeStatus {
                available: true,
                adapter_name: Some(adapter_name),
                backend: Some(backend),
                error: None,
            })
        }
        Err(error) => Ok(GpuRuntimeStatus {
            available: false,
            adapter_name: None,
            backend: None,
            error: Some(error),
        }),
    }
}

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

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct FrontendReadyReport {
    shell: bool,
    inspector: bool,
    heading: String,
    root_text: String,
    width: f64,
    height: f64,
}

fn append_ui_smoke_report(contents: &str) -> Result<(), String> {
    if let Some(path) = std::env::var_os("HUMANPRO_UI_SMOKE_REPORT") {
        use std::io::Write as _;
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(PathBuf::from(path))
            .map_err(|error| format!("Could not open UI smoke report: {error}"))?;
        file.write_all(contents.as_bytes())
            .map_err(|error| format!("Could not append UI smoke report: {error}"))?;
    }
    Ok(())
}

#[tauri::command]
fn frontend_ready(
    window: tauri::WebviewWindow,
    report: FrontendReadyReport,
) -> Result<(), String> {
    let valid = report.shell
        && report.inspector
        && report.width >= 900.0
        && report.height >= 600.0
        && report.root_text.contains("Библиотека")
        && report.root_text.contains("Инспектор")
        && report.heading.to_lowercase().contains("фотостудия");
    let diagnostic = format!(
        "ui-ready={}\nshell={}\ninspector={}\nheading={}\nroot-text={}\nwidth={}\nheight={}\n",
        valid,
        report.shell,
        report.inspector,
        report.heading,
        report.root_text.replace('\n', " "),
        report.width,
        report.height
    );
    append_ui_smoke_report(&diagnostic)?;
    if !valid {
        return Err(format!(
            "React workspace did not pass readiness checks ({}x{}, shell={}, inspector={})",
            report.width, report.height, report.shell, report.inspector
        ));
    }

    window
        .show()
        .map_err(|error| format!("Failed to show HumanPro window: {error}"))?;
    let _ = window.set_focus();
    Ok(())
}

#[tauri::command]
fn app_info() -> AppInfo {
    // This marker distinguishes a loaded React runtime from a native window
    // whose WebView never navigated to the bundled frontend.
    let _ = append_ui_smoke_report("react-mounted=true\nwaiting-for-ui-ready=true\n");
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
fn ui_smoke_fixture_path() -> Option<String> {
    // Expose the fixture only to the packaged-app smoke test, never to normal users.
    std::env::var_os("HUMANPRO_UI_SMOKE_REPORT")?;
    let path = std::env::var_os("HUMANPRO_RAW_TEST_IMAGE")?;
    let path = PathBuf::from(path);
    path.is_file().then(|| path.to_string_lossy().into_owned())
}

#[tauri::command]
fn ui_smoke_image_ready(
    width: u32,
    height: u32,
    exposure_ev: f32,
    preview_changed: bool,
) -> Result<(), String> {
    std::env::var_os("HUMANPRO_UI_SMOKE_REPORT")
        .ok_or_else(|| "UI smoke reporting is disabled".to_string())?;
    if width == 0 || height == 0 || (exposure_ev - 0.5).abs() > 0.001 || !preview_changed {
        return Err(format!(
            "RAW preview smoke check failed ({}x{}, exposure={} EV, changed={})",
            width, height, exposure_ev, preview_changed
        ));
    }
    append_ui_smoke_report(&format!(
        "ui-image-ready=true\nimage-width={}\nimage-height={}\nexposure-ev={}\nexposure-preview-changed={}\n",
        width, height, exposure_ev, preview_changed
    ))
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

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ToneAdjustments {
    exposure_ev: f32,
    contrast: f32,
    highlights: f32,
    shadows: f32,
    whites: f32,
    blacks: f32,
}

#[tauri::command]
async fn render_tone_preview(
    document_id: u64,
    adjustments: ToneAdjustments,
    documents: State<'_, DocumentStore>,
    gpu: State<'_, GpuRuntimeStore>,
) -> Result<PreviewUpdateResponse, String> {
    let source = documents.get(document_id)?;
    let mut active = gpu.runtime.lock()
        .map_err(|_| "GPU runtime state is unavailable".to_string())?.clone();
    if active.is_none() {
        let initialized = tauri::async_runtime::spawn_blocking(
            humanpro_gpu::GpuRuntime::initialize_blocking,
        ).await.map_err(|error| format!("GPU initialization worker failed: {error}"))?;
        if let Ok(runtime) = initialized {
            let runtime = Arc::new(runtime);
            let mut slot = gpu.runtime.lock()
                .map_err(|_| "GPU runtime state is unavailable".to_string())?;
            if slot.is_none() { *slot = Some(Arc::clone(&runtime)); }
            active = slot.clone();
        }
    }
    let preview_data_url = tauri::async_runtime::spawn_blocking(move || {
        let developed = if let Some(runtime) = active {
            runtime.render_tone_texture(
                &source, adjustments.exposure_ev, adjustments.contrast,
                adjustments.highlights, adjustments.shadows, adjustments.whites, adjustments.blacks,
            ).or_else(|_| apply_tone_adjustments(&source, adjustments))?
        } else {
            apply_tone_adjustments(&source, adjustments)?
        };
        encode_preview_data_url(&developed)
    })
    .await
    .map_err(|error| format!("Tone preview worker failed: {error}"))??;

    Ok(PreviewUpdateResponse { preview_data_url })
}

fn smoothstep(edge0: f32, edge1: f32, value: f32) -> f32 {
    let t = ((value - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn apply_tone_adjustments(
    source: &LinearPixelBuffer,
    edits: ToneAdjustments,
) -> Result<LinearPixelBuffer, String> {
    let values = [
        edits.exposure_ev,
        edits.contrast,
        edits.highlights,
        edits.shadows,
        edits.whites,
        edits.blacks,
    ];
    if values.iter().any(|value| !value.is_finite()) {
        return Err("Tone adjustments must contain only finite values".into());
    }
    if source.channels != 3 || source.data.len() != source.width as usize * source.height as usize * 3 {
        return Err("Tone development requires a packed RGB linear image".into());
    }

    let exposure = 2.0_f32.powf(edits.exposure_ev.clamp(-20.0, 20.0));
    let contrast = 1.0 + edits.contrast.clamp(-100.0, 100.0) / 100.0;
    let highlights = edits.highlights.clamp(-100.0, 100.0) / 100.0;
    let shadows = edits.shadows.clamp(-100.0, 100.0) / 100.0;
    let whites = edits.whites.clamp(-100.0, 100.0) / 100.0;
    let blacks = edits.blacks.clamp(-100.0, 100.0) / 100.0;

    let mut output = Vec::with_capacity(source.data.len());
    for pixel in source.data.as_chunks::<3>().0 {
        let exposed = [pixel[0] * exposure, pixel[1] * exposure, pixel[2] * exposure];
        let luminance = (0.2126 * exposed[0] + 0.7152 * exposed[1] + 0.0722 * exposed[2]).max(0.0);
        let shadow_mask = 1.0 - smoothstep(0.0, 0.5, luminance);
        let highlight_mask = smoothstep(0.5, 1.5, luminance);
        let black_mask = 1.0 - smoothstep(0.0, 0.35, luminance);
        let white_mask = smoothstep(0.65, 1.5, luminance);

        for channel in exposed {
            let contrasted = (channel - 0.18) * contrast + 0.18;
            let tonal = shadows * shadow_mask * 0.25
                + highlights * highlight_mask * 0.25
                + blacks * black_mask * 0.2
                + whites * white_mask * 0.2;
            output.push((contrasted + tonal).max(0.0));
        }
    }

    LinearPixelBuffer::new(source.width, source.height, 3, output)
        .map_err(|error| format!("Tone development produced an invalid image: {error}"))
}

fn apply_linear_exposure(
    source: &LinearPixelBuffer,
    exposure_ev: f32,
) -> Result<LinearPixelBuffer, String> {
    if !exposure_ev.is_finite() {
        return Err("Exposure must be a finite EV value".into());
    }
    let gain = 2.0_f32.powf(exposure_ev.clamp(-20.0, 20.0));
    let data = source.data.iter().map(|sample| sample * gain).collect();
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

fn encode_preview_data_url(linear: &LinearPixelBuffer) -> Result<String, String> {
    if linear.channels != 3 {
        return Err("Only RGB images are supported by the preview bridge".into());
    }
    // This is the explicit display boundary. The document source remains linear;
    // only this bounded PNG preview is converted to sRGB8 and quantized.
    let pixels = linear.to_srgb8().map_err(|error| error.to_string())?;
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
        .setup(|app| {
            let window_config = app
                .config()
                .app
                .windows
                .iter()
                .find(|window| window.label == "main")
                .cloned()
                .ok_or_else(|| std::io::Error::other("Main window configuration is missing"))?;
            // The generated config may retain the Vite devUrl when the binary is
            // built directly with cargo. A packaged executable must always load
            // the bundled frontend through Tauri's asset protocol.
            let mut window_config = window_config;
            window_config.url = tauri::WebviewUrl::App("index.html".into());
            let _ = append_ui_smoke_report("configured-window-url=app://index.html\n");
            let window = tauri::WebviewWindowBuilder::from_config(app.handle(), &window_config)?
                .visible(false)
                .on_navigation(|url| {
                    let _ = append_ui_smoke_report(&format!("webview-navigation={}\n", url));
                    true
                })
                .on_page_load(|_webview, payload| {
                    let _ = append_ui_smoke_report(&format!(
                        "webview-page-load={:?}\nwebview-page-url={}\n",
                        payload.event(),
                        payload.url()
                    ));
                })
                .build()?;
            let startup_url = window.url().map(|url| url.to_string()).unwrap_or_else(|error| format!("url-error:{error}"));
            let _ = append_ui_smoke_report(&format!(
                "native-window-created=true\nnative-window-url={}\n",
                startup_url
            ));

            // Match RapidRAW's startup handshake: React explicitly reveals the
            // window after mounting. Never leave users with an invisible app if
            // frontend initialization fails before it can send that signal.
            let fallback_window = window.clone();
            std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_secs(5));
                if !matches!(fallback_window.is_visible(), Ok(true)) {
                    eprintln!("HumanPro frontend readiness timed out; forcing window visible.");
                    let _ = fallback_window.show();
                    let _ = fallback_window.set_focus();
                }
            });
            Ok(())
        })
        .manage(DocumentStore::default())
        .manage(GpuRuntimeStore::default())
        .invoke_handler(tauri::generate_handler![
            app_info,
            gpu_runtime_status,
            frontend_ready,
            open_image_path,
            ui_smoke_fixture_path,
            ui_smoke_image_ready,
            close_image_document,
            render_image_preview,
            render_tone_preview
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
    fn tone_adjustments_are_neutral_by_default_and_preserve_source() {
        let source = LinearPixelBuffer::new(1, 1, 3, vec![0.2, 0.4, 0.8]).unwrap();
        let edits = ToneAdjustments {
            exposure_ev: 0.0, contrast: 0.0, highlights: 0.0,
            shadows: 0.0, whites: 0.0, blacks: 0.0,
        };
        let result = apply_tone_adjustments(&source, edits).unwrap();
        assert_eq!(result.data, source.data);
        assert_eq!(source.data, vec![0.2, 0.4, 0.8]);
    }

    #[test]
    fn tone_adjustments_change_pixels_without_mutating_the_document() {
        let source = LinearPixelBuffer::new(2, 1, 3, vec![0.05, 0.05, 0.05, 0.8, 0.8, 0.8]).unwrap();
        let edits = ToneAdjustments {
            exposure_ev: 0.0, contrast: 25.0, highlights: -40.0,
            shadows: 35.0, whites: -20.0, blacks: 15.0,
        };
        let result = apply_tone_adjustments(&source, edits).unwrap();
        assert_ne!(result.data, source.data);
        assert_eq!(source.data, vec![0.05, 0.05, 0.05, 0.8, 0.8, 0.8]);
        assert!(result.data.iter().all(|value| value.is_finite() && *value >= 0.0));
    }

    #[test]
    fn tone_adjustments_reject_non_finite_values() {
        let source = LinearPixelBuffer::new(1, 1, 3, vec![0.5, 0.5, 0.5]).unwrap();
        let edits = ToneAdjustments {
            exposure_ev: 0.0, contrast: f32::NAN, highlights: 0.0,
            shadows: 0.0, whites: 0.0, blacks: 0.0,
        };
        assert!(apply_tone_adjustments(&source, edits).is_err());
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
