fn main() {
    // Tauri's default Windows resource path is icons/icon.ico. Keep it explicit
    // so the required application icon remains visible to the build configuration.
    let attributes = tauri_build::Attributes::new()
        .windows_attributes(
            tauri_build::WindowsAttributes::new().window_icon_path("icons/icon.ico"),
        );
    tauri_build::try_build(attributes).expect("failed to run tauri-build");
}
