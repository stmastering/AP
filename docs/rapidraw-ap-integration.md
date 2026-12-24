# RapidRAW + AP integration notes

## Source of truth

The AP portrait implementation is present in `src/humanpro/`:

- `portrait_ai.py`: MediaPipe face landmarks, multi-pass detection, BiSeNet parsing, feature protection, and mask composition.
- `abpn.py`: the two ABPN model contracts, smoothing, blemish probability, Telea fill, and mask-limited compositing.
- `image_ops.py`: AP's masked image operations and preview compositing.
- `app.py`: the PySide6 behavior reference, including portrait controls, mask state, preview workers, batch workers, export, and per-photo settings.
- `model_manager.py` and `models/manifest.yaml`: local model resolution and pinned model hashes.

The model binaries are not checked into `models/`; CI downloads them from the manifest/workflow URLs and verifies SHA-256 before use. No extra user-supplied archive is currently required.

## Port status and remaining parity work

1. The Rust mask now uses the 478-point landmarks to protect both eyes, both eyebrows, and lips; it also excludes BiSeNet feature classes `[2, 3, 4, 5, 6, 9, 11, 12, 13]`, dilates the protected region, feathers the skin edge with the 2.2-pixel Gaussian, and clears protected pixels. Unit tests cover semantic exclusions and landmark-protected regions.
2. SCRFD returns bounding boxes, not the 478-point MediaPipe mesh. The production portrait pipeline now uses only dense MediaPipe landmark results for skin-mask geometry and ABPN face crops. Box-only SCRFD detections are explicitly filtered from mask candidates; SCRFD is not currently part of the production face-mask path, matching the Python reference.
3. The Windows inference smoke test proves that MediaPipe, BiSeNet, and both LiteRT models execute. It does not yet prove face detection, mask boundaries, or retouch quality against a real portrait fixture. A golden-image comparison with the Python reference remains required before declaring visual parity.

Do not simplify the original algorithm to close these remaining gaps.

## Runtime packaging

RapidRAW and AP now both use `ort` rc.15/API 22 with ONNX Runtime 1.24.4. The Windows package stages one SHA-256-verified `onnxruntime.dll` and both engines initialize against that same runtime. Do not package two different ONNX Runtime DLLs with the same module name in one process. MediaPipe and LiteRT DLLs remain AP-specific and are staged alongside the AP model bundle.

## Baseline verification

The AP Windows workflow at commit `95754b52a98d801f14e0885e3fa877f0388f67e7` passed:

- React typecheck and production frontend build;
- packaged Windows AI inference smoke test with the pinned MediaPipe, ONNX Runtime, LiteRT, and model files;
- complete workspace tests;
- Clippy with warnings denied;
- Windows release executable build;
- packaged app startup, React workspace, Tauri IPC, RAW image preview, and exposure-preview change;
- Windows runtime DLL compatibility checks and artifact upload.

The separate RapidRAW workflow validates the upstream editor base before AP-specific integration is layered onto it.

## RapidRAW host bridge (first vertical slice implemented)

The AP integration workflow now applies a narrowly scoped, commit-pinned patch to the RapidRAW submodule before compiling it. The patch exposes RapidRAW's existing process-wide ONNX Runtime environment as `ai::models::shared_environment()`; it does not initialize a second runtime or change the submodule pointer. The base Windows workflow validates that this patch still applies to the reviewed RapidRAW commit.

The bridge now registers AP's native `humanpro_retouch_preview` Tauri command and adds a HumanPro card to RapidRAW's AI panel. The command:
- obtains the current non-destructive editor render from RapidRAW's existing warped-image cache;
- lazily initializes the verified AP model bundle and MediaPipe/LiteRT runtimes;
- reuses RapidRAW's process-wide ONNX Runtime environment;
- runs AP's 478-point MediaPipe detection, BiSeNet skin parsing/protected-feature mask, and ABPN retouch;
- returns a retouched preview and the exact soft mask used for compositing.

This is the first executable vertical slice, **not yet a complete editing integration**. The returned result is currently displayed as a diagnostic preview inside the AI panel; it is not yet committed to RapidRAW's adjustment graph, history, sidecar, or export path. Those are the next required steps. The standalone RapidRAW workflow is now manual-only; the AP Rust foundation workflow typechecks/builds the integrated host frontend and checks the combined Rust host. Do not describe the app as complete until preview, undo/redo, persistence, and export all use the same AP result.
