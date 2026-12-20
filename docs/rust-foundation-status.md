# Rust foundation status

Date: 2026-12-20  
Branch: feature/rust-rewrite-foundation

## Included
- Cargo workspace: app, UI, core, imaging, AI, RAW, batch, and storage crates.
- egui/eframe + wgpu desktop shell.
- Initial contracts for documents, recipes, history, pixel buffers, AI, RAW, and batch jobs.
- Architecture document and four accepted ADRs.
- Windows CI workflow for formatting, compilation, tests, and Clippy.

## Explicitly not migrated
Python/PySide6 remains intact. No production codecs, RAW implementation, ML runtime, LUT/color engine, retouch algorithm, or full editor UI has been ported. Recipe parameter defaults/ranges are placeholders. No performance or visual parity claim is made.

## Next gate
Run Windows CI and validate dependency resolution. Then add golden fixtures/contracts for orientation and color metadata, LUT interpolation, white balance/tint, portrait masks, ABPN tensor preprocessing, and RAW decode settings.
