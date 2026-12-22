# ADR 0007: Use native Rust adapters for the established AI models
- Status: Accepted
- Date: 2026-12-20

## Decision
- MediaPipe Face Landmarker: use the maintained Rust binding to the official MediaPipe Tasks C API, configured with 50 faces and the existing 0.18 detector/presence thresholds.
- BiSeNet ResNet18 v2: use ONNX Runtime through the Rust ort binding. Keep tensor names and tensor layout inside the adapter; preserve RGB, ImageNet normalization, NCHW float32 and 19-class output semantics.
- ABPN smoothing and blemish models: use Google's LiteRT runtime through a separate adapter in the next stage; do not convert the TFLite files to a different architecture or approximate their outputs.

## Deployment
The MediaPipe binding supports Windows x64 and can load a separately packaged native library through MEDIAPIPE_LIB. The native runtime DLL must be packaged and version-pinned; no unverified download is performed by the application. ONNX Runtime binaries are managed by the pinned ort dependency and must be included in the application distribution.

## Compatibility
All adapters are replaceable behind humanpro-ai traits. Their output must pass the same Python golden fixtures before being enabled in production.
