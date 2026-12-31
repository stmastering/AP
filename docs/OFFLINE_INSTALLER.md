# Offline Windows installer

This build variant starts from the pinned AP baseline `940cf4cdc0dee67ede8d7c4fc8e07a19071b6012` and packages the four active runtime model assets beside `AP.exe`:

- `face_landmarker.task` — face detection and landmarks.
- `resnet18_v2.onnx` — semantic face parsing / skin mask.
- `skin-smooth-512-gpu.tflite` — ABPN smoothing blend map.
- `skin-blemish-768-gpu.tflite` — ABPN blemish detection.

The Windows workflow downloads these files during CI, decompresses the two gzip assets, and verifies each final file against the SHA-256 pinned in `models/manifest.yaml` before creating the installer. Inno Setup recursively includes `dist/AP`, so the models are installed under `{app}/models`.

The existing model manager searches `{app}/models` first and validates each model hash. A complete valid bundle is therefore reused on first launch without downloading. Network access is still used by CI to build the installer; it is not required on the user's first launch or during normal local inference.

Only active runtime assets are included. Redundant ML Kit files, experimental `retouch.tflite`, and the Android-only JNI library are not included.

The face-parsing checkpoint has non-commercial research-only terms as recorded in `THIRD_PARTY_NOTICES.md`. This package is for the project's non-commercial research use and must not be redistributed for commercial use. Keep the third-party notices with the installed application.

## Validation required

- Confirm all four downloaded model hashes in the Windows Actions log.
- Confirm the installer contains the `models` directory and all four model files.
- Install on a clean Windows machine with network disabled.
- Launch AP and open a portrait; verify face landmarks, parsing, ABPN smoothing and blemish detection.
- Confirm the model-download progress UI is skipped when the local bundle is valid.
