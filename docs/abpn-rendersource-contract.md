# ABPN RenderSource layer contract

Pinned RapidRAW revision: `2f000f91bd634c4483050b3753e064b8b97a4428`.

## Verified cache boundaries

`RenderSource::identity()` identifies source pixels and dimensions. Keep the derived ABPN result out of this identity; it is not a replacement source image.

`RenderSource::key()` identifies transform, active effects and live-retouch state. `render/gpu/output.rs` checks both source identity and transform key before reusing its rendered source texture and guided coefficients. The ABPN layer revision must therefore contribute to `RenderSource::key()`, alongside both model SHA-256 digests and ABPN parameters. Otherwise changed ABPN settings can reuse a stale pre-processor texture. Do not overload `source.id` or mutate source pixels to force invalidation.

## Layer contract

The source-stage order is geometry warp, working-size downscale, live retouch, depth effects, frame transform, final downscale.

The ABPN RGB result and face alpha must be aligned to the same source coordinate space and composited after live retouch, before depth effects and frame transform. The host patch stores premultiplied working RGB in the RGBA16 layer and face alpha in its A component; the shader adds premultiplied layer RGB directly while attenuating source RGB by one minus alpha. Layer construction rejects non-finite half-floats and alpha values outside [0,1]. Preserve source alpha. If alpha is instead passed through the existing followed-mask route, read the red channel of that RGBA result, not its alpha channel.

## Verified colour-space facts

In `render/color_space.rs`, RapidRAW declares `WORKING = REC2020` and builds its working ICC profile as **Rec.2020 primaries with an sRGB transfer curve**. Thus working texture RGB is not linear-light RGB, and it is not sRGB primaries. The colour module exposes the relevant linear-primary matrices as `working_to_srgb()` and `srgb_to_working()`, as well as sRGB transfer encode/decode functions.

The AP ABPN implementation accepts 8-bit BGR, converts it to RGB, normalizes to [0,1], and feeds NHWC float32 tensors. Its smoothing equation and final masked blend operate on these gamma-encoded 8-bit-domain values. The current model path is therefore an SDR sRGB-domain operation, not a scene-linear Rec.2020 operation.

For an in-range SDR working pixel, the colour-primary conversion required at the ABPN boundary is:

1. Decode the working RGB values with the sRGB transfer curve to linear-light values.
2. Apply the linear matrix `WORKING_TO_SRGB` to obtain linear sRGB.
3. Encode with the sRGB transfer curve before quantization and model input.
4. For the ABPN result, decode sRGB to linear-light, apply `SRGB_TO_WORKING`, then encode with the working profile's sRGB transfer curve before compositing in RapidRAW's working texture.

The matrices alone are insufficient; applying them directly to gamma-encoded RGB is incorrect. The conversion must use the exact RapidRAW helpers/conventions, including their extended-range handling where applicable.

## SDR-only policy (no HDR support)

The applyable first-stage host patch is `patches/rapidraw/0002-abpn-sdr-colour-boundary.patch`. It adds `abpn_working_to_srgb8` and `abpn_srgb8_to_working` using RapidRAW's existing transfer functions and primary matrices, plus focused clipping/neutral-round-trip tests. Apply it after the face-input patch against the pinned revision. This is a colour-boundary helper only: it does not add model inference, a RenderSource layer, or compositing. The patch has been authored but has not yet been applied or compiled against the submodule.

ABPN is an SDR-only feature. Do not add an HDR inference path, HDR model variant, inverse tone-map, or highlight-reconstruction stage.

At the ABPN boundary, convert RapidRAW working RGB to sRGB using the exact order: sRGB-transfer decode, linear Rec.2020-to-sRGB primary matrix, sRGB-transfer encode. Then clamp each encoded channel to [0,1] and quantize to the uint8 RGB domain expected by the existing AP preprocessing. This intentionally clips out-of-sRGB gamut values and values above SDR white; that loss is part of the explicitly SDR-only feature contract, not an HDR-preserving conversion.

Run the existing ABPN models and preserve their preprocessing, smoothing equation, blemish threshold/inpainting, and face-alpha blend. Convert the resulting sRGB RGB layer back to RapidRAW working RGB using sRGB-transfer decode, linear sRGB-to-Rec.2020 matrix, and the working sRGB-transfer encode. Composite the layer with the separate face alpha in the existing working texture. The untouched source remains unchanged outside the alpha.

The UI/API must identify the operation as SDR retouch and must not advertise HDR preservation. Do not silently route HDR data through an alternate tone mapper: the ABPN boundary's clamp is the defined SDR conversion. Add regression tests for values below zero, within [0,1], and above one so clipping and round-trip behaviour are intentional and stable.

## Cache split

Keep inference cache separate from GPU render cache. Its key includes geometry-corrected analysis-source identity, face-analysis `path_hash`, both model SHA-256 digests, and preprocessing/ABPN parameters.

The followed alpha additionally depends on live-retouch key/space. Preview and export may use different working dimensions: retain a canonical inference result and resample RGB layer and alpha independently into each target working size using matching sampling rules.

## Implementation gate

Before a renderer patch, resolve the SDR/HDR policy, specify layer ownership/lifetime across preview and export, and test no-retouch, clone/heal/liquify, crop/rotation, multiple faces, and preview/export parity. No composite code or runtime claim is made by this contract.


## Next host integration seam (pinned source inspection)

The pinned `RenderSource` is constructed through `new` and `gpu` in normal rendering; the only direct struct-literal construction found in the pinned source is the gained-image branch in `export/size_estimate.rs`. Any additive layer field must be initialized in both constructors and explicitly propagated through that export-size-estimation literal. The layer should be owned independently of the borrowed source pixels (an `Arc`-owned immutable result is appropriate), so preview/export lifetimes do not depend on a transient inference call.

The source encoder has a single confirmed insertion point immediately after `LiveRetouch::encode` and before the effects block. The encoder's existing `ComputeEncoder::map` accepts CPU float data into GPU textures, and its `run` API supports a dedicated compute group; this is sufficient for uploading a working-RGB layer and scalar alpha and compositing them without changing RapidRAW's base source identity. The layer must be validated against `transform.working_size(source.size)` before rendering. Its immutable revision belongs in `RenderSource::key()`. This is the intended narrow renderer patch; it does not yet provide ABPN inference or preview/export layer production.

## GPU upload and composite implementation details (pinned API inspection)

The initial seam description above is valid, with one important upload constraint: `ComputeEncoder::map` is a byte upload, not a numeric format converter. It forwards the supplied byte slice to `create_texture_with_data` using the requested texture format. Therefore the CPU-owned immutable layer must use explicit GPU-compatible packing:

- Pack premultiplied working RGB and face alpha as four half-float components per pixel (RGBA16Float / RapidRAW `IMAGE_FORMAT`), with RGB in the first three components and alpha in the fourth; do not pass tightly packed three-channel `f32` data to an RGBA16Float texture.
- Check exact pixel count, dimensions, finite values, and the layer revision before upload. Reject mismatched dimensions rather than silently stretching in the composite pass.
- The composite compute pass samples the current source and uploaded RGBA16Float layer; writes to a fresh `IMAGE_FORMAT` stage texture; blends RGB as `source.rgb * (1 - clamp(layer.a, 0, 1)) + layer.rgb`; and copies source alpha unchanged.

The pinned compute framework requires registering a new `Group` in the enum, `Group::ALL`, and `Group::source()` shader-entry list before `ComputeEncoder::run` can dispatch a new entry point. Its common bind-group layout provides sampled inputs at bindings 0–5, uniform parameters at 7, and RGBA16Float output at binding 9 (via `Out::F16`). A dedicated shader entry and group are therefore required; merely calling `map` and `run` with an unregistered group is not sufficient. The output must be a separate texture to avoid read/write aliasing.

The renderer patch must also define how the layer is resampled for preview versus full-resolution export before constructing the `RenderSource` layer. The renderer seam itself should only consume a layer already aligned to the exact working size; it must not guess a resampling policy. Keep the CPU layer immutable and `Arc`-owned, and include its stable revision in the render key. These details refine the intended implementation; no renderer code has yet been applied or compiled.

## Renderer patch artifact 0003 (not yet applied)

`patches/rapidraw/0003-abpn-rendersource-composite.patch` is the proposed narrow host-side consumer. Apply it only to the pinned RapidRAW submodule after `0001-face-analysis-retouch-input.patch` and `0002-abpn-sdr-colour-boundary.patch`. It adds an immutable `Arc`-owned `AbpnLayer`, validates RGBA16Float byte count and scalar-alpha length, rejects non-finite alpha and working-size mismatch, propagates the layer through the export size-estimation struct literal, and includes the layer revision/dimensions in `RenderSource::key()` without changing `identity()`.

The current patch uploads one prepacked source-space RGBA16Float layer containing premultiplied RGB and alpha, warps and downsamples all four channels together, then blends after live retouch and before effects. The WGSL stage writes a separate RGBA16Float texture and preserves source alpha. The producer must supply already aligned working-size data; preview/export resampling and the ABPN inference producer are intentionally outside this patch.

This artifact has been authored against the pinned source inspection, but has **not** been applied with `git apply --check`, Rust-formatted, compiled, or exercised on a GPU. Its blend equation and host integration therefore remain unverified. Before calling the renderer integration complete, apply it in a disposable submodule worktree, fix any context/API issues, add CPU-side layer validation tests and GPU tests for alpha 0/1/fractional values, cache-key invalidation and identity stability, and run the native Rust test/build workflow. The Python CI run does not validate this patch.


## Static audit of renderer patch 0003 against pinned source

A second read-only source audit was performed against commit `2f000f91bd634c4483050b3753e064b8b97a4428`. It confirms the patch's referenced host APIs and insertion points at source level:

- `Group` is a fieldless enum indexed by its discriminant in the `Group::ALL` pipeline array. The pinned array has 14 entries; adding `Abpn` to the enum, array, and `source()` match is structurally consistent.
- `ComputeEncoder::map` accepts `&[f32]` and delegates to `map_bytes`; `map_bytes` forwards bytes to `create_texture_with_data`. The patch's prepacked 8-byte-per-pixel RGBA16Float upload matches the texture format's texel size.
- `ComputeEncoder::texture(label, size, format)`, `Grid::new(size)`, `run(group, entry, &params, dst, inputs, Out::F16(view), Bind::default())`, and the common WGSL bindings used by the proposed shader all exist with the expected signatures/layout.
- The pinned `IMAGE_FORMAT` is `Rgba16Float`; `Out::F16` writes binding 9. The common shader prelude declares `params.grid`, `t0`–`t5`, `out_f16`, and `outside()`, matching the new WGSL entry point.
- The only direct `RenderSource { ... }` literal found by pinned-source code search is the gained-image branch in `export/size_estimate.rs`; 0003 propagates the new field there. Both regular constructors are also initialized by the patch.
- The current render sequence confirms the proposed stage order: geometry warp, working-size downscale, live retouch, then effects. The ABPN composite is inserted between live retouch and effects.

This is a static API/context audit only. It is **not** equivalent to applying the patch: no local checkout or disposable worktree was available to run `git apply --check`, `cargo fmt`, `cargo check`, Rust tests, or GPU shader validation. In particular, the patch still needs real compilation and execution tests. The `revision` supplied to `AbpnLayer::new` must be a stable content/configuration revision derived from both model digests, preprocessing and retouch parameters, and the generated layer content; otherwise equal revision/size pairs can collide in the render cache. The patch currently treats that revision as caller-supplied and does not compute it itself.


## Follow-up: align ABPN layer before the GPU geometry pipeline

A review of the actual preview and export call sites exposed a producer/consumer mismatch in renderer patch 0003. Both paths construct a `RenderSource` from an image that is still in pre-warp source coordinates:

- Preview: `prepare_preview_source` returns a working image plus a `SourceTransform`; `process_preview_job` then creates `RenderSource::new(...)` and passes it through the renderer.
- Export: `process_image_for_export_pipeline` creates `RenderSource::edited(...).scaled(...)`; geometry warp and working-size downscale are likewise performed later by `RenderSource::encode` on the GPU.

The current 0003 API instead requires `AbpnLayer.size == transform.working_size(pixels.dimensions())`. A producer that runs before `RenderSource::encode` cannot naturally satisfy that contract without independently reproducing the renderer's geometry warp/downscale or introducing an extra GPU readback/pass. That creates avoidable preview/export parity risk. The existing face mask and ABPN result are naturally produced in the pre-warp coordinates of the image being retouched.

**Required correction before applying 0003:** change the layer contract to source-pixel coordinates, matching `RenderSource::pixels.dimensions()`. The renderer should upload the layer at source dimensions and apply the exact same geometry warp and working-size downscale used by the source before compositing. This makes the layer and source share the same transform implementation and avoids CPU-side geometry duplication. The composite remains after LiveRetouch and before effects/frame transform.

Prefer packing the retouched working-RGB result in RGBA16Float with the face alpha in the fourth component. Then the existing RGBA warp/downscale operations can transform RGB and alpha together with identical sampling. The composite shader reads the layer alpha as the blend weight and preserves the source alpha. This removes the separate R32Float upload and avoids maintaining two independently transformed textures. Validate all four half-float components for finiteness and constrain/clip the mask alpha to [0,1] at layer construction or production.

Preview and export may have different pre-warp source dimensions because each prepares its own working image. Keep a canonical ABPN inference result/cache, then resample the RGB result and face alpha together to the exact `RenderSource::pixels.dimensions()` before constructing the layer. The renderer then applies its own authoritative geometry warp and working-size downscale. Cache identity must include source/base-image identity, face-analysis identity, model digests, preprocessing/settings, and output dimensions; the render-layer revision must change whenever any of those inputs changes.

Consequently, 0003 as currently authored is **not ready to apply**, even if its API calls are statically consistent. Revise the patch and this contract first, then validate with a disposable checkout using `git apply --check`, Rust formatting/build/tests, and GPU tests. No actual patch application or runtime validation has occurred.


### Alpha-channel caveat for the proposed source-space layer

The packed-RGBA approach above needs one additional host change. The pinned `tf_warp` shader does preserve the input alpha channel: it samples channel 3 and writes it to the output alpha. However, the existing `tf_downscale` shader explicitly accumulates RGB only and writes alpha as `1.0`. Therefore it would erase a face mask packed in RGBA16Float alpha whenever `working_size != source.size`.

Do not route the packed layer through the existing `downscale` helper unchanged. Add a dedicated RGBA-preserving downscale entry (for example `tf_downscale_rgba`) that area-averages all four channels with the same footprint and weights as `tf_downscale`, register it in the existing Transform compute group, and use it only for the ABPN layer. Alternatively, keep alpha in R32Float and implement corresponding dedicated R32 warp/downscale passes. The current patch adds `tf_downscale_rgba` to preserve all four channels; verify it with fractional mask-edge coverage. Tests must verify mask values survive geometry warp and downscale, including fractional edge coverage; testing only alpha 0/1 at native resolution is insufficient.


## Revised renderer consumer design (supersedes the earlier working-size layer contract)

Patch 0003 has been revised to accept an ABPN layer in the exact pre-warp dimensions of `RenderSource::pixels`, then send that layer through RapidRAW's own spatial pipeline before compositing:

1. Upload the immutable source-space layer as RGBA16Float.
2. If geometry warp is enabled, run the same `WarpModel`/transform shader used for source pixels. The warp helper now accepts a `photometric` switch: the source path enables vignette and gain-map adjustments; the ABPN layer path disables those photometric changes while retaining lens/distortion/TCA coordinate alignment.
3. If working-size downscale is needed, use a dedicated `tf_downscale_rgba` entry. The existing `tf_downscale` writes alpha=1 and must not be used for a face-coverage channel.
4. Composite after live retouch and before effects/frame transform.

The RGBA layer is **premultiplied** before entering the GPU geometry pipeline: RGB stores `retouched_working_rgb * face_alpha`, alpha stores face coverage. Warp and area downscale therefore filter premultiplied colour and coverage together, avoiding colour fringes at soft-mask edges. The composite computes `source.rgb * (1 - alpha) + premultiplied_layer.rgb` and preserves source alpha. The producer must use the exact same alpha that defines the ABPN result, clamp it to [0,1], and premultiply after converting the retouched SDR sRGB result back to RapidRAW working RGB.

This revision addresses the previously identified coordinate mismatch and alpha-loss issue. It remains a proposed patch only: no local application, `git apply --check`, Rust compile, WGSL validation, or GPU test has been performed. Before use, verify the patch against a disposable checkout of the pinned revision and add tests for geometry on/off, photometric warp disabled for the layer, alpha 0/1/fractional, downscale edge coverage, and cache invalidation. The patch also remains only the renderer consumer; it does not yet create the ABPN layer from the AP inference pipeline or establish preview/export parity.


## Automated patch-application gate

Added `.github/workflows/rapidraw-integration.yml` to check out the pinned submodule, assert the exact RapidRAW revision, apply 0001 → 0002 → 0003 in order with `git apply --check`, and run `cargo fmt --check`. The first run is `51644895819` and was still in progress at the time this note was written. This workflow deliberately does not run `cargo check`: the pinned RapidRAW `build.rs` downloads platform runtime and FFmpeg binaries during build, so compilation needs a separate controlled environment with those artifacts available. It also does not claim GPU execution. RapidRAW's own contribution guide requests manual testing rather than automated tests, so runtime validation remains a manual gate.


### Patch gate findings

The first CI attempts did not reach 0002 or 0003: 0001 failed to apply at the face-analysis insertion hunk. The hunk has since been changed to an insertion anchored at the existing `fn inside` declaration, and a final newline was added after the runner reported a truncated/corrupt hunk at EOF. The latest validation run, `51645654536`, is queued; do not treat 0001, 0002, or 0003 as apply-verified until that run reaches the patch and formatting steps successfully.
