# AP ABPN inference backend boundary

Status: adapter seam introduced; the Rust implementation is **not yet connected**.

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

The existing Rust `AbpnRuntime` is a persistent-session library, not a Python extension or C ABI. A future adapter must provide a stable native boundary with:

- explicit create/load and destroy operations;
- model-specific inference calls with exact element counts;
- checked pointers, lengths, and finite normalized input/output values;
- owned output buffers with an explicit release operation (no borrowed Rust Vec pointers);
- serialized access to the mutable LiteRT runners;
- error codes plus retrievable diagnostic text;
- model identity/version information suitable for render-cache keys.

Windows packaging and native dependency loading must be validated in CI before enabling this backend in normal AP installations.

## Acceptance gates before use by AP users

1. Native adapter builds and loads on supported Windows environments.
2. Both model outputs match the pinned Python LiteRT reference on a varied corpus, not only one synthetic tensor.
3. End-to-end retouch parity is measured on real portrait crops, including faces near image edges and multiple faces.
4. Preview and export use the same selected backend and pixel semantics.
5. Failure is explicit and visible; no silent quality downgrade.
6. Python LiteRT remains the default until parity, packaging, and performance are demonstrated.

RapidRAW remains a selective reference only. This backend boundary does not import its UI, document model, or rendering pipeline.
