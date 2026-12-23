use std::{env, path::PathBuf};

fn main() {
    let manifest = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("manifest directory"))
        .join("windows-app.manifest");
    println!("cargo:rerun-if-changed={}", manifest.display());

    // Tauri's resource compilation runs in humanpro-desktop, a library crate.
    // The final Windows executable is linked by humanpro-app, so embed the
    // activation-context manifest at this binary link boundary as well.
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows")
        && env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc")
    {
        println!("cargo:rustc-link-arg-bins=/MANIFEST:EMBED");
        println!("cargo:rustc-link-arg-bins=/MANIFESTINPUT:{}", manifest.display());
    }
}
