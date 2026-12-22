# HumanPro Rust rewrite — architecture audit

Audit date: 2026-12-20
Audited branch: feature/rust-rewrite-foundation

## Product target

HumanPro is intended to become a local-first Windows portrait editor: large central image viewport, responsive right-hand editing tools, a bottom photo filmstrip, non-destructive edits, portrait-aware retouching, presets, and reliable full-resolution export. The Python application remains the behavioral reference until Rust reaches measured feature and image-quality parity.

## Current implementation verified in source

| Area | Present in Rust branch | Status |
|---|---|---|
| Workspace | Nine crates with separated domain, imaging, AI, model, RAW, batch, storage, UI and app boundaries | Foundation |
| Desktop shell | eframe/egui + wgpu executable | Implemented; Windows runtime still needs real-machine verification |
| Raster I/O | JPEG, PNG, TIFF, WebP, BMP decode/encode; EXIF orientation applied | Basic path implemented |
| Preview | Open one raster and display it in central viewport | Implemented |
| Develop controls | Recipe fields, sliders and XMP import | Live preview now covers exposure, contrast, highlights, shadows, whites, blacks, temperature, tint, vibrance and saturation |
| Texture/clarity/dehaze | Controls and recipe fields exist | Not implemented in renderer; UI labels this explicitly |
| Export | Raster encode path and UI export action | Basic raster export; metadata/profile preservation not yet complete |
| LUT | Native 3D .cube parser exists | Not connected to editor render/export |
| Portrait AI | Face geometry, masks, pipeline orchestration and MediaPipe/ONNX/LiteRT adapters exist | Not wired into desktop document workflow |
| Models | Four pinned model specifications and offline hash verification | Model files are not in repository; model bundle is not shipped in current Rust artifact |
| RAW | LibRaw abstraction and MSVC backend source | Not a complete tested camera RAW workflow |
| Batch | Batch item/status domain types | No scheduler, queue UI or execution/export pipeline |
| Storage/history | Recipe JSON I/O and bounded history domain | Not integrated into UI; no document session lifecycle |
| Windows package | CI builds EXE and creates ZIP | Runtime dependency closure and launch on clean Windows machine not yet verified |

## Architectural assessment

The crate boundaries are directionally sound and align with the intended separation of concerns. The UI currently owns too much application behavior: image decoding, preview conversion, recipe controls and export are directly orchestrated in the egui app. Before adding more features, introduce an application/document service that owns source pixels, recipe state, render invalidation, export and background task lifecycle. Keep egui as a view/controller only.

The image path currently decodes full-resolution raster data into an RGB8 buffer and creates a full-size egui texture. That is not suitable for 24–45 MP editing as the only preview path. Add bounded display proxies, immutable source storage, generation-tagged background rendering, and full-resolution export from the original source. Avoid doing full-frame CPU work synchronously on the UI thread.

The edit state is a flat list of fields, not yet a versioned operation graph with validated ranges and algorithm versions. Preserve compatibility with XMP mapping, but define a canonical recipe schema before implementing more tools.

The model resolver requires all four models and verifies pinned hashes, but the model assets are absent from the repository. The README/manifest distribution statements must not be interpreted as proof that the Rust ZIP contains those assets. Model loading should be an explicit capability with actionable missing-model diagnostics; no silent download or fallback.

The RAW crate currently exposes a decoder boundary, but a working decode implementation is only compiled for Windows MSVC and needs camera-specific fixture coverage. Do not advertise RAW support until end-to-end tests pass.

## Priority implementation plan

1. **Build and launch reliability**
   - Complete all-features Windows CI.
   - Inspect PE imports and package every non-system runtime DLL.
   - Add a package self-test (launch, smoke test, close) on the CI runner.
   - Produce a ZIP with a clear root folder, EXE, required DLLs, README, and verified assets only.
   - Test extraction and launch on a clean Windows 10/11 x64 machine.

2. **Core editing loop**
   - Move document, source pixels, recipe and render orchestration out of UI.
   - Use a display proxy and background/debounced rendering.
   - Add before/after, zoom/pan, reset, undo/redo and persistent recipe save/load.
   - Implement all visible controls or hide/disable controls not yet implemented.
   - Add golden pixel tests for each operation and ensure preview/export share the same operation implementation.

3. **Color pipeline**
   - Port white balance, tone curve, tone controls, HSL and 3D LUT from the Python reference.
   - Define color-space, transfer-function, alpha, ICC and metadata behavior.
   - Verify LUT preview/export parity.

4. **Portrait retouch**
   - Wire model bundle, face landmarker, semantic parser and retouch engine into the document pipeline.
   - Add verified local model provisioning and clear license/redistribution decisions.
   - Compare face boxes, semantic labels, masks, intermediate model maps and final pixels against Python golden fixtures.
   - Keep full-resolution processing tiled and bounded in memory.

5. **RAW and batch**
   - Finish and test LibRaw integration against exact Canon/Nikon sample files and metadata.
   - Add multi-select import, filmstrip, queue execution, cancellation, progress and sequential export.
   - Validate output dimensions, metadata and memory behavior on large images.

## Release gate

A successful Rust compile is not a release. A preview ZIP is not a complete editor. A release candidate requires passing tests and Clippy, Windows package dependency inspection, a CI launch smoke test, clean-machine startup, and end-to-end photo open → edit → save verification. AI/RAW claims additionally require their own model/camera parity gates.
