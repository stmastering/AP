fn main() {
    // The Tauri library build script cannot attach PE resources to the
    // downstream executable. Embed the app manifest from the binary crate.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        let mut resource = winres::WindowsResource::new();
        resource.set_manifest_file("windows.manifest");
        resource
            .compile()
            .expect("failed to embed the Windows application manifest");
    }
}
