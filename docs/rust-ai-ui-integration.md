# Rust portrait AI: UI integration plan

Status: implementation in progress. This document distinguishes implemented inference components from the still-missing editor integration.

## Current verified architecture

The `humanpro-ai` crate already contains:

- `PortraitAiPipeline`: face detection, face parsing, skin-mask assembly and ABPN retouch orchestration.
- MediaPipe Face Landmarker adapter (478-point landmarks, serialized inference).
- BiSeNet ONNX adapter (512x512 RGB input, ImageNet normalization, NCHW float32, 19-class output).
- LiteRT ABPN adapter (512x512 smoothing and 768x768 blemish probability maps).
- CPU-compatible Telea inpainting and mask-limited compositing.
- Unit fixtures for OpenCV-compatible resize, blur, inpainting and pipeline geometry.

These components are not yet invoked by `HumanProApp`. The current editor's preview and export still use the basic develop renderer only. A successful CI build therefore does not demonstrate AI retouch in the application.

## Integration blockers to resolve before enabling the UI

1. **Runtime deployment.** The selected crates establish the Windows bundle names: `libmediapipe.dll` (MediaPipe Tasks C API), `onnxruntime.dll` (ONNX Runtime loaded dynamically), and `libLiteRt.dll` (LiteRT). The MediaPipe dependency disables its default `download` feature, so it will not fetch its native library automatically. The new `RuntimeLibraries` resolver validates that all three files exist before the pipeline initializes. The remaining release task is to acquire pinned, compatible x64 binaries, ship them beside the executable (or in `runtime/\`), and verify their transitive DLL dependencies. A file-presence check is not a substitute for actually loading each runtime.
2. **Threading.** Inference must run on a worker thread. The egui update loop must never wait for face detection, parsing or ABPN inference.
3. **Image formats.** The editor stores RGB pixels; the ABPN interface accepts packed BGR8 while detection/parser accept RGB8. Convert explicitly at the boundary and test channel order.
4. **Non-destructive state.** Keep the original decoded image immutable. Store the retouched result as a separate render layer/state so disabling retouch or changing strength always recomputes from the original, not from an already retouched frame.
5. **Preview/export parity.** Preview may use a bounded proxy, but final export must rerun the same pipeline on full-resolution source pixels. Never export the preview-sized result.
6. **Failure behavior.** Missing models, missing DLLs, no detected faces and inference errors must leave the ordinary develop preview and export usable. Report the reason in the UI; do not silently substitute an unmasked whole-image filter.
7. **User control.** AI retouch must run only after an explicit user action. Model acquisition must not block opening or editing a photo.

## Required implementation sequence

1. Add a Windows runtime resolver that searches the application directory and an explicitly configured runtime directory; validate every required file before initializing any runtime.
2. Add a UI-owned AI service initialized off the UI thread. Return typed progress/results through a channel; serialize calls to the existing runtime sessions.
3. Add an explicit **Run AI retouch** action and a strength control. Disable the action while a job is active and ignore stale results after the source photo changes.
4. Preserve source pixels and store the result separately. Re-render develop controls on top of the selected source/retouch state without accumulating edits.
5. Route full-resolution export through the same selected retouch state and full-resolution source. Add deterministic tests for no-face, multi-face, mask protection, cancellation/stale-job handling and preview/export consistency.
6. Extend the Windows workflow to package the verified runtime DLLs and run a real inference smoke test against a small redistributable fixture. A GUI startup smoke test alone is insufficient.

## Release gate

Do not describe Rust AI retouch as integrated or release-ready until the packaged Windows executable can load all three runtimes, process a real portrait locally, preserve protected facial features/background, and produce a full-resolution export. Record the test image provenance and compare output against the Python reference with explicit tolerances.
