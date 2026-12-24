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
