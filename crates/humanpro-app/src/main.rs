#![cfg_attr(target_os = "windows", windows_subsystem = "windows")]

use std::{fs::{self, OpenOptions}, path::PathBuf};

fn log_file_path() -> PathBuf {
    let base = std::env::current_exe()
        .ok()
        .and_then(|path| path.parent().map(|dir| dir.to_path_buf()))
        .unwrap_or_else(std::env::temp_dir);
    let preferred = base.join("logs");
    if fs::create_dir_all(&preferred).is_ok() {
        return preferred.join("humanpro.log");
    }

    let fallback = std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir)
        .join("HumanPro")
        .join("logs");
    let _ = fs::create_dir_all(&fallback);
    fallback.join("humanpro.log")
}

fn main() -> eframe::Result<()> {
    // The Windows GUI subsystem keeps the application from opening a console.
    // Diagnostics are retained in a file beside the portable app (or in the
    // user's local app-data directory when the install folder is read-only).
    if let Ok(log_file) = OpenOptions::new()
        .create(true)
        .append(true)
        .open(log_file_path())
    {
        let _ = tracing_subscriber::fmt()
            .with_env_filter(
                tracing_subscriber::EnvFilter::try_from_default_env()
                    .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
            )
            .with_ansi(false)
            .with_writer(log_file)
            .try_init();
    }

    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_inner_size([1440.0, 900.0])
            .with_min_inner_size([1024.0, 700.0]),
        ..Default::default()
    };

    eframe::run_native(
        "HumanPro",
        options,
        Box::new(|cc| {
            cc.egui_ctx.set_visuals(eframe::egui::Visuals::dark());
            Ok(Box::new(humanpro_ui::HumanProApp::default()))
        }),
    )
}
