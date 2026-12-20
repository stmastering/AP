# AI runtime packaging contract

The production pipeline uses the exact four model files declared in models/manifest.yaml. They are local bundle assets, not downloaded by the application.

## Required files
- models/face_landmarker.task
- models/resnet18_v2.onnx
- models/skin-smooth-512-gpu.tflite
- models/skin-blemish-768-gpu.tflite

humanpro-models resolves the bundle from HUMANPRO_MODEL_DIR, executable-relative models/, executable-relative _internal/models/, or the source checkout models/ directory. Every asset is checked against its maximum size, file signature (where defined), and pinned SHA-256 before use.

## Native runtime libraries
- MediaPipe: package the official MediaPipe Tasks C API native library and pass its full path to MediaPipeFaceLandmarker::load_with_runtime. It sets MEDIAPIPE_LIB before MediaPipe is first initialized.
- ONNX Runtime: package onnxruntime.dll and pass its full path to OnnxBiSeNetParser::load_with_runtime. It initializes ort with load-dynamic.
- LiteRT: package the LiteRT native runtime DLLs produced by the pinned litert-sys build. No editor-time download is used.

## Startup
1. Resolve and verify ModelBundle.
2. Resolve native runtime DLL paths beside the executable.
3. Call PortraitAiPipeline::load_from_bundle before worker threads are started.
4. If any model or runtime is missing, report a clear diagnostic and keep the editor usable without AI; never fall back to a different model.

The repository does not yet include a release packaging script for the native DLLs. Windows bundle smoke tests are a release gate.
