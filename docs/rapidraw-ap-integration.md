# RapidRAW + AP integration notes

## Source of truth

The AP portrait implementation is present in `src/humanpro/`:

- `portrait_ai.py`: MediaPipe face landmarks, multi-pass detection, BiSeNet parsing, feature protection, and mask composition.
- `abpn.py`: the two ABPN model contracts, smoothing, blemish probability, Telea fill, and mask-limited compositing.
- `image_ops.py`: AP's masked image operations and preview compositing.
- `app.py`: the PySide6 behavior reference, including portrait controls, mask state, preview workers, batch workers, export, and per-photo settings.
- `model_manager.py` and `models/manifest.yaml`: local model resolution and pinned model hashes.

The model binaries are not checked into `models/`; CI downloads them from the manifest/workflow URLs and verifies SHA-256 before use. No extra user-supplied archive is currently required.

## Important parity gaps in the current Rust port

1. `humanpro-ai::build_face_skin_mask` currently ignores the 478-point landmarks. The Python reference additionally protects BiSeNet classes `[2, 3, 4, 5, 6, 9, 11, 12, 13]`, fills convex hulls for both eyes, both eyebrows, and lips, dilates the protected area with an ellipse, then applies the 2.2-pixel Gaussian feather and clears protected pixels.
2. SCRFD returns bounding boxes, not the 478-point MediaPipe mesh. The production portrait pipeline now uses only dense MediaPipe landmark results for skin-mask geometry and ABPN face crops. Box-only SCRFD detections are explicitly filtered from mask candidates; SCRFD is not currently part of the production face-mask path, matching the Python reference.
3. The current Windows inference smoke test proves that MediaPipe, BiSeNet, and both LiteRT models execute. It does not yet prove portrait detection or mask quality on a real face image.

These are explicit parity tasks, not permission to simplify the original algorithm.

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
