# HumanPro / RapidRAW integration — implementation log

## Protected refs

- Never commit, push, merge, or rewrite `main` or `Stebel`.
- Integration work is isolated on `work/humanpro-rapidraw-integration`.
- The protected branch name observed through GitHub is lowercase `main`. A branch named exactly `Stebel` was not returned by the branch search; its protection remains an explicit project constraint.

## Verified baseline

The current AP baseline is a local-first PySide6 application, not yet a Tauri/Rust application. Its documented active stack includes MediaPipe Face Landmarker, LiteRT/ABPN, OpenCV, rawpy, and a native 3D LUT engine. Existing source modules include `abpn.py`, `portrait_ai.py`, `image_ops.py`, `tone_engine.py`, `lut_engine.py`, `compute_backend.py`, and `session_cache.py`.

The application already has a bounded preview proxy, background QThread workers, generation IDs for stale-result protection, a cached masked preview blend, and a zoomable viewport. These mechanisms should be retained and improved rather than replaced wholesale.

## Milestone 1 — shared non-destructive edit state

Added `humanpro.edit_recipe.EditRecipe` as a versioned, deterministic serialization format for the currently documented retouch, LUT, white-balance and tint controls. It stores parameters, not rendered pixels. Strict validation prevents invalid slider values and unsupported blend modes from reaching preview/export.

This is the first seam for connecting the existing PySide6 editor to a future Rust renderer without duplicating UI state or baking edits into source pixels.

## Next integration gates

1. Wire recipe state into the single-photo editor, per-photo batch settings, undo/redo and sidecar persistence without changing current rendering output.
2. Build parity fixtures: same source + same recipe must produce equivalent preview/export settings and stable masks.
3. Profile current CPU/CUDA backend and ABPN inference separately; only claim GPU acceleration for paths with a verified device/backend.
4. Introduce the RapidRAW-inspired renderer behind an adapter. Keep the existing renderer as a tested fallback until image parity and export parity pass.
5. Add UI motion only after interactions are stable: animated panel transitions, non-blocking slider updates, and debounced high-quality refinement.

## Acceptance criteria

- Existing portrait retouch and LUT behavior remains available.
- Source pixels remain immutable while editing.
- Invalid or stale preview jobs cannot overwrite the current image.
- Preview and export consume the same versioned edit recipe.
- CI tests pass on the isolated integration branch before any merge is proposed.

## Architecture decision — RapidRAW is the rendering source of truth

The integration target is the existing RapidRAW implementation, not a second renderer inspired by it. Reuse its Rust/Tauri/wgpu architecture and algorithms wherever they already exist; do not create parallel OpenCV/Python implementations for capabilities already provided by RapidRAW.

Verified RapidRAW implementation areas (upstream `CyberTimon/RapidRAW`, default branch):

- `src-tauri/src/render/gpu/processor.rs`: central GPU processor; existing denoise, sharpening, mask and cache paths.
- `src-tauri/src/render/gpu/pipelines.rs` and `compute.rs`: existing GPU pipeline and compute infrastructure.
- `src-tauri/src/render/gpu/output.rs` and `render/source.rs`: render output/source orchestration and cache-facing flow.
- `src-tauri/src/decode/raw_processing.rs` and `decode/develop.rs`: RAW decode and develop pipeline.
- `src-tauri/src/render/uniforms.rs`, `render/color_space.rs`, and `render/agx.rs`: shared adjustment parameters, color science and AgX implementation.
- `src-tauri/src/effects/light.rs`: existing GPU light-effects implementation; masks and adjustment structures are shared with the renderer.

Integration rules:

1. Treat upstream RapidRAW code and behavior as authoritative for rendering, color management, masks, denoise/sharpen, cache, preview and export. First locate and call/reuse an existing implementation; only add code where a concrete missing capability is demonstrated.
2. Port AP-specific portrait/face analysis and ABPN retouch as an isolated extension/plugin stage that feeds RapidRAW's image/mask/adjustment interfaces. Do not replace RapidRAW's decoder, renderer, color pipeline or GPU effects with Python equivalents.
3. Keep the edit recipe as a parameter/state contract. Map its controls to RapidRAW's native adjustment structures; avoid maintaining duplicate algorithm implementations in the UI layer.
4. The current Python `effects_engine.py` denoise/sharpen routines are transitional compatibility code, not the target rendering engine. They must not be expanded as a competing implementation. Replace their final preview/export role with RapidRAW's existing GPU path when the renderer adapter is available, preserving a fallback only where platform support requires it and parity is tested.
5. Before each new feature, record the upstream file/API reused, the AP-specific adapter required, and the test proving preview/export parity. Do not claim GPU execution unless the operation is actually dispatched through RapidRAW's wgpu path.
6. Keep changes isolated to `work/humanpro-rapidraw-integration`; never modify `main` or `Stebel`.

This decision supersedes the earlier wording “RapidRAW-inspired renderer”: the goal is direct reuse/integration of RapidRAW's working implementation, not a reimplementation of its architecture.
