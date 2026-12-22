# litert-sys

Raw FFI bindings to Google's LiteRT 2.x C API.

This is the unsafe FFI layer — most users want the safe wrappers in the
[`litert`](https://crates.io/crates/litert) crate instead. Pre-generated
bindings ship for every supported target so no `libclang` is required on
end-user machines.

At build time, `litert-sys/build.rs` downloads the pinned LiteRT prebuilt
shared libraries (Google Git LFS for desktop, Google Maven AAR for Android),
SHA-256-verifies them against in-crate checksums, and caches them under
`$XDG_CACHE_HOME/litert-sys/`. Every target flows through one pure-Rust
download path — no CMake, no Bazel, no shell scripts.

See the [workspace README](https://github.com/offbit-ai/LiteRT#readme) for
the full feature matrix, platform support, and contributor guide.

## License

Licensed under the Apache License, Version 2.0. The vendored C headers and
the downloaded prebuilt binaries are Apache-2.0 © Google LLC; see
[`NOTICE`](https://github.com/offbit-ai/LiteRT/blob/main/NOTICE).

## HumanPro compatibility patch

This vendored copy is based on upstream LiteRT-rs `litert-sys 0.2.1`
(commit `a1e05b53f7736b89f282708972a02a517374e6f4`). The Windows x64
pre-generated binding models the `unsigned int rank` and `bool has_strides` bitfields as separate
storage units, followed by three bytes of alignment padding. This keeps
`dimensions` and `strides` at MSVC C ABI offsets 8 and 40 (structure size 72 bytes). This is required by the pinned
LiteRT 2.1.4 runtime, whose C header uses adjacent `unsigned int` and `bool`
bitfields. A synthetic ABI test guards the layout.
