# AP ABPN inference backend boundary

Status: AP backend seam, Rust LiteRT runtime, C ABI, and Python `ctypes` adapter are connected to the application engine factory. Python LiteRT remains the default; native LiteRT is explicitly selectable at process startup.

## Ownership

AP keeps ownership of the complete portrait-retouch pipeline:

1. Face Landmarker and BiSeNet produce face boxes and the skin mask.
2. AP extracts a padded square face crop and converts BGR to RGB.
3. AP resizes each model input with OpenCV `INTER_AREA` and normalizes it to float32 `[0, 1]`.
4. The inference backend runs only the smoothing or blemish model.
5. AP validates the output geometry and performs smoothing math, blemish thresholding, Telea repair, mask blending, and composition with the source image.
6. `RecipeRenderer` applies the configured retouch strength and subsequent LUT, white balance, denoise, and sharpening stages identically for preview and export.

The backend seam is `ABPNInferenceBackend` in `humanpro.abpn`. Its contract is deliberately narrow:

- `infer("smoothing", tensor)`: input is contiguous-compatible HWC float32, shape 512×512×3.
- `infer("blemish", tensor)`: input is HWC float32, shape 768×768×3.
- Input values are normalized RGB in [0, 1].
- Return an HWC float32 tensor: 512×512×3 for smoothing, 768×768×1 for blemish.
- Raise a clear exception on load or inference failure; do not silently return the original image or switch backends mid-render.
- `model_abi()` reports the backend's observed tensor ABI.

The engine serializes backend calls under its existing inference lock. A native LiteRT adapter must keep its persistent model sessions behind that serialization boundary (or provide equivalent internal synchronization).

## Rust adapter requirements

The Rust `AbpnRuntime` now has a C ABI in `integration/litert-rust-smoke/src/lib.rs`, consumed by `NativeABPNBackend` in `humanpro.abpn_native`. Set `AP_ABPN_BACKEND=native` and `AP_ABPN_NATIVE_LIBRARY` to the built `libap_litert_smoke` shared library before starting AP to select it. The model files are resolved through AP's existing model manager. Omit these variables (or set `AP_ABPN_BACKEND=python`) to retain the standard Python LiteRT runtime. A requested native backend fails clearly at startup/use if its library cannot be loaded; AP does not silently change backend during a render. The application closes the shared runtime after its worker threads have stopped. The current boundary provides:

- explicit create/load and destroy operations;
- model-specific inference calls with exact element counts;
- checked pointers, lengths, and finite normalized input/output values;
- owned output buffers with an explicit release operation (no borrowed Rust Vec pointers);
- serialized access to the mutable LiteRT runners;
- error codes plus retrievable diagnostic text;
- backend/model ABI information for runtime diagnostics. The AP render contract already supports explicit model fingerprints when model-aware caching is introduced.

CI now builds the Rust cdylib on both Linux and Windows. The Windows job stages the produced AP DLL beside LiteRT.dll and exercises both model calls through the same Python ctypes adapter; the adapter explicitly adds the native library directory to Windows DLL dependency lookup. Linux CI additionally compares both model outputs with Python LiteRT. A complete end-user installer containing the native DLL pair and selecting the native backend by default is still not part of the standard package.

## Acceptance gates before use by AP users

1. **Done (Linux CI):** native adapter builds and loads; both model calls work through Rust and Python `ctypes`; outputs are compared with the pinned Python LiteRT reference on the current deterministic smoke input. This is not yet a varied image corpus.
2. **Pending:** compare both model outputs across a varied corpus and quantify tolerances.
3. **Pending:** measure end-to-end retouch parity on real portrait crops, including faces near image edges and multiple faces.
4. **Pending:** prove preview and export use the same selected backend and pixel semantics.
5. **Pending:** validate explicit, visible failure behavior in the application.
6. **In progress:** Windows CI now builds, stages, and loads the native adapter with LiteRT.dll; a complete packaged installer and first-run deployment path remain to be integrated.
7. Python LiteRT remains the default installation setting; native selection is an explicit deployment opt-in until installer integration and real-photo quality are confirmed.

RapidRAW remains a selective reference only. This backend boundary does not import its UI, document model, or rendering pipeline.
