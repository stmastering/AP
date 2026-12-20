# Rust foundation status

Date: 2026-12-20  
Branch: feature/rust-rewrite-foundation

## Implemented foundation
- Cargo workspace: app, UI, core, imaging, models, AI, RAW, batch, and storage crates.
- Native egui/eframe + wgpu desktop shell.
- Core document, recipe, bounded undo/redo and pixel-buffer contracts.
- Raster JPEG/PNG/TIFF/WebP/BMP decode/encode with EXIF orientation application and ICC profile retention.
- Portrait AI orchestration: full-frame, small-face recovery, overlapping tile detection, coordinate mapping, IoU de-duplication, BiSeNet skin masks, convex landmark protection, and ABPN retouch stages.
- Runtime adapters for MediaPipe Tasks, ONNX Runtime and LiteRT behind Cargo features.
- Offline model resolver with size, signature and pinned SHA-256 verification; no model downloads.
- Architecture document, ADRs and Windows CI workflow.

## Still in progress / not parity-certified
- CI for the complete all-features workspace must pass before calling the foundation build-verified.
- Native MediaPipe and ONNX Runtime DLLs need a packaging step and end-to-end startup verification.
- LiteRT Telea inpainting and resampling must be compared against the Python/OpenCV reference on golden fixtures.
- RAW/LibRaw decoder is still an interface boundary.
- LUT, white balance, tone/color engine, tiled full-resolution renderer, batch scheduler and full editor UI are not yet ported.
- Recipe fields/ranges are placeholders pending exact legacy mapping.
- No visual-quality or performance parity claim is made yet.

## Model policy
The four production weights are unchanged and verified by the hashes in models/manifest.yaml. The repository currently contains the manifest, not the large model files; packaged builds must include the complete models/ directory. The editor must not download or silently substitute weights.

## Next gate
Pass Windows all-features CI, then add a verified local model bundle to the test environment and compare Python/Rust detector boxes, 19-class labels, soft masks, ABPN intermediate maps and final retouched outputs. Only after that proceed to LUT/color engine and RAW.
