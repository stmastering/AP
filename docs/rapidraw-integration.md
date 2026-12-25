# HumanPro / RapidRAW integration — implementation log

## Authoritative product and reuse decision (2026-12-25)

AP is the product. AP owns its product identity, UX, visual design, interaction model, document/session model and application roadmap. We are building a distinct portrait-editing product with its own interface; RapidRAW is not the application shell that AP must become.

The AP owner explicitly approves selective reuse and adaptation of RapidRAW's proven source code, algorithms and modules where they materially improve AP. RapidRAW may also be used as a behavioral/visual reference for selected interaction patterns, but its interface is not the AP interface and must not be copied wholesale.

Implementation policy:

1. **Keep AP's product and interface independent.** Build AP's own PySide6/native UI and AP-specific portrait workflow. Reuse ideas and selectively adapt useful controls/patterns, but design the AP workspace around AP requirements and branding.
2. **Reuse working engineering, not duplicate it blindly.** Audit RapidRAW for mature RAW decode/develop, color management, GPU compute, masks, geometry, cache, preview/export, denoise/sharpen and retouch modules. For each candidate, identify exact files/APIs, dependencies, license, platform support and tests before porting or integrating it.
3. **ABPN remains AP-specific.** Integrate the existing AP models and retouch logic as an additive stage, using reusable RapidRAW face analysis/masks and render interfaces where they are proven to fit. Preserve model hashes, preprocessing and output semantics.
4. **Use adapters at boundaries.** AP document/recipe/session and UI must not depend directly on RapidRAW's private application state. Introduce narrow AP-owned interfaces around selected modules; keep the option to replace a module without rewriting the UI.
5. **One final pixel pipeline.** AP preview and export must use the same ordered operations and parameter semantics. A RapidRAW-derived module is accepted only after AP fixture tests demonstrate correct pixels, masks, geometry behavior and preview/export parity.
6. **No wholesale application migration.** Do not replace AP's product shell with RapidRAW's Tauri/React interface or turn AP into a branded RapidRAW fork. A native Rust component or selected Rust module may be integrated behind AP-owned interfaces when justified.
7. **License compliance is mandatory.** RapidRAW is AGPL-3.0. Preserve provenance and notices for reused code, track all modifications, review dependencies and satisfy applicable source-disclosure/distribution obligations before shipping. The owner's reuse approval does not override the upstream license or third-party rights.

This section supersedes any older wording in this log that describes RapidRAW as AP's application shell, the sole product UI, or an implementation that AP must wholesale adopt. Historical audits and test results below remain useful evidence, but architecture decisions must follow this section.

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

## ABPN preview/export consistency fix

The PySide6 ABPN path now returns the generated face-region layer separately from its mask blend. Preview, single-photo export, and batch export all apply the same soft face mask and strength curve exactly once; full-resolution export uses a tiled blend to bound temporary memory. Previously, preview blended an already mask-composited ABPN result through the face mask a second time, while export blended only once. This caused preview/export intensity and edge coverage to diverge.

Requested ABPN retouch now fails the affected export item if face analysis or model inference fails, rather than silently exporting an image without the requested retouch. A photo with no detected face remains a valid no-op.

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

## Historical source-reuse audit — superseded by authoritative product decision above

The integration target is the existing RapidRAW implementation, not a second renderer inspired by it. Reuse its Rust/Tauri/wgpu architecture and algorithms wherever they already exist; do not create parallel OpenCV/Python implementations for capabilities already provided by RapidRAW.

Verified RapidRAW implementation areas (upstream `CyberTimon/RapidRAW`, source snapshot pinned for this audit: [`2f000f91bd634c4483050b3753e064b8b97a4428`](https://github.com/CyberTimon/RapidRAW/commit/2f000f91bd634c4483050b3753e064b8b97a4428); re-check upstream before syncing):

- `src-tauri/src/render/gpu/processor.rs`: central GPU processor; existing denoise, sharpening, mask and cache paths.
- `src-tauri/src/render/gpu/pipelines.rs` and `compute.rs`: existing GPU pipeline and compute infrastructure.
- `src-tauri/src/render/gpu/output.rs` and `render/source.rs`: render output/source orchestration and cache-facing flow.
- `src-tauri/src/decode/raw_processing.rs` and `decode/develop.rs`: RAW decode and develop pipeline.
- `src-tauri/src/render/uniforms.rs`, `render/color_space.rs`, and `render/agx.rs`: shared adjustment parameters, color science and AgX implementation.
- `src-tauri/src/effects/light.rs`: existing GPU light-effects implementation; masks and adjustment structures are shared with the renderer.

Integration rules:

1. Treat upstream RapidRAW code and behavior as authoritative for rendering, color management, masks, denoise/sharpen, cache, preview and export. First locate and call/reuse an existing implementation; only add code where a concrete missing capability is demonstrated.
2. Port AP-specific portrait/face analysis and ABPN retouch as an isolated extension/plugin stage that feeds RapidRAW's image/mask/adjustment interfaces. Do not replace RapidRAW's decoder, renderer, color pipeline or GPU effects with Python equivalents.
3. Keep the edit recipe as a parameter/state contract. Map its controls to RapidRAW's native adjustment structures; avoid maintaining duplicate algorithm implementations in the UI layer.
4. The current Python `effects_engine.py` denoise/sharpen routines are transitional compatibility code, not the target rendering engine. They must not be expanded as a competing implementation. Replace their final preview/export role with RapidRAW's existing GPU path when the renderer adapter is available, preserving a fallback only where platform support requires it and parity is tested.
5. Before each new feature, record the upstream file/API reused, the AP-specific adapter required, and the test proving preview/export parity. Do not claim GPU execution unless the operation is actually dispatched through RapidRAW's wgpu path.
6. Keep changes isolated to `work/humanpro-rapidraw-integration`; never modify `main` or `Stebel`.

This decision supersedes the earlier wording “RapidRAW-inspired renderer”: the goal is direct reuse/integration of RapidRAW's working implementation, not a reimplementation of its architecture.

## Verified feature reuse map (source inspection)

RapidRAW already includes more portrait/AI infrastructure than the initial audit recorded. This mapping was checked against upstream commit `2f000f91bd634c4483050b3753e064b8b97a4428`; re-check upstream before syncing. Prefer these exact implementations over AP duplicates:

| HumanPro capability | Existing RapidRAW implementation | Integration decision |
| --- | --- | --- |
| Face landmarks / face fitting | `masks/face.rs`: `fit_faces`, `analyze_faces`; `ai/models.rs`: `face_landmarks()` | Reuse RapidRAW face analysis; do not run a second MediaPipe detector in the editor. |
| Face / skin / hair masks | `masks/face.rs`: `compose_face_mask`; `ai/commands.rs`: `generate_face_mask`; `ai/models.rs`: `face_segmenter()` | Reuse RapidRAW's cached analysis and part masks as the ABPN input mask. Validate mask-part semantics against AP before removing AP fallback. |
| AI subject / foreground / depth masks | `masks/ai.rs`, `ai/processing.rs`, `ai/models.rs` | Reuse native mask generation and mask adjustment flow. |
| Denoise | `effects/denoise.rs`, `render/gpu/processor.rs::denoised`; optional `ai/bm3d.rs` | Reuse native GPU denoise and existing AI BM3D implementation; do not call AP OpenCV NLM in the final render path. |
| Local retouch / clone / heal / liquify | `retouch/clone_heal.rs`, `retouch/live.rs`, `retouch/liquify.rs`, `retouch/inpainting.rs`, `retouch/object_removal.rs` | Extend existing retouch tools/state rather than introducing a second retouch canvas or patch format. |
| Preview, export, cache, color pipeline | `render/gpu/processor.rs`, `render/gpu/output.rs`, `render/preview.rs`, `render/cache_utils.rs`, `render/uniforms.rs`, `render/agx.rs` | Use RapidRAW's renderer and preview/export lifecycle as the only final pixel pipeline. |

### AP-specific functionality that remains genuinely additive

The AP ABPN stage is distinct: `abpn.py` runs two LiteRT/TFLite models (512×512 RGB smoothing map and 768×768 single-channel blemish probability), applies the published smoothing blend equation, then uses a Telea inpaint blend for detected blemishes and blends the result through a face mask. RapidRAW's existing face masks can supply the mask/face regions; its existing clone/heal and inpainting tools are not a drop-in replacement for this neural skin-smoothing model.

The AP model manifest identifies both TFLite assets as Apache-2.0. RapidRAW currently uses ONNX Runtime for its face landmark and segmentation models. Do not silently substitute different weights or rewrite the ABPN network. The next implementation gate is to select a native Rust-compatible LiteRT/TFLite inference route (or a validated model conversion) and prove tensor-shape, output-range and image-parity equivalence against AP fixtures. Only after that gate should the ABPN stage be connected to RapidRAW's face-mask and render pipeline.

### Repository integration constraint — revised

RapidRAW is an application crate, not a clean standalone rendering library: its rendering modules are private and coupled to its own app state, GPU context, caches and request types. Therefore AP must not assume that adding RapidRAW as a Cargo dependency exposes those internals. For each selected capability, either extract/port the required implementation with its dependencies into an AP-owned module, or maintain a narrow audited adapter/fork boundary where that is technically cleaner. The integration choice is made per module, not by migrating AP's product shell onto RapidRAW. AP owns the UI and product workflow; RapidRAW is a selective implementation source.


## Milestone 2 — pin RapidRAW as a selective source reference

The integration branch carries RapidRAW at `rapidraw/`, pinned to upstream commit `2f000f91bd634c4483050b3753e064b8b97a4428`. The submodule is a reproducible source reference for audits and selective module reuse; it does not define AP's application shell or require AP to adopt RapidRAW's UI/runtime wholesale.

Checkout with:

```bash
git clone --recurse-submodules https://github.com/stmastering/AP.git
# or, in an existing checkout:
git submodule update --init --recursive
```

Advance the reference only through an explicit upstream audit. For each selected module, document its source path/commit, license, copied or adapted files, dependencies, AP adapter, platform support and parity tests. AP may keep its own implementation where it is already better suited to the portrait workflow; do not duplicate a RapidRAW capability without a measured reason. The next milestone is to select and integrate the highest-value reusable modules behind AP-owned interfaces while continuing to build AP's own UI and product experience.


### ABPN runtime investigation — native Rust path identified

The runtime gate now has a concrete candidate: Google's official `google-ai-edge-litert` Rust crate (crate library name `litert`). Its current Rust API loads existing `.tflite` files through `LiteRTModelExecutor` / `SignatureRunner`, supports reusable float tensor buffers, and exposes the CompiledModel runtime. The crate's build script downloads the LiteRT C++ SDK and native runtime; it requires Clang and CMake. The inspected build target matrix includes Windows x86_64, Linux x86_64/aarch64 and macOS aarch64 (plus Android targets); macOS Intel is not listed. See [Google LiteRT Rust API](https://docs.rs/google-ai-edge-litert/latest/litert/) and [official setup guide](https://developers.google.com/edge/litert/overview).

The official crate's current high-level API has now been checked against its published Rust docs (crate version 0.2.2 at the time of review): create `Options` with `LiteRtHwAccelerator::Cpu`, load each pinned model with `LiteRTModelExecutor::from_file`, create a `SignatureRunner` using `SignatureIndex::DEFAULT`, then use `set_input(InputOutputIndex::from(0), ...)`, `run`, and `get_output(InputOutputIndex::from(0), ...)` with reusable buffers. AP's Python loader addresses tensors by input/output detail index, so the native adapter must not assume a `serving_default` signature or hard-code tensor names; validate index 0's shape and float32 type at runtime. The wrapper owns the runtime/model/compiled-model lifetime and allows independent runners per worker. Start with the CPU accelerator for a deterministic native smoke test; do not describe this as GPU inference. Before adding the crate to the product build, confirm the two ABPN files expose a usable default signature and expected index-0 tensor lengths, and check the crate build requirements (Clang and CMake) on every supported packaging target. The separate wgpu renderer remains responsible for GPU compositing.

This is the preferred integration candidate over a Python sidecar or an unverified ONNX conversion. It is not yet accepted as production-compatible: both ABPN assets still need a native smoke test for their exact input/output tensor names, shapes, float32 element type, supported operators, and numerical output parity. Keep the existing Apache-2.0 weights and the AP preprocessing/blending equations unchanged. If a target platform cannot build the official runtime, keep that platform explicitly unsupported for ABPN until a separately validated runtime is available; do not silently substitute another model.


## Audit of the parallel Rust/UI experiment (2026-12-24)

Before importing code from the separate `feature/rust-ai-ui-integration` branch, its RapidRAW bridge was reviewed. It is not a drop-in continuation of this integration branch and must not be merged wholesale:

- The branches have diverged substantially (the feature branch is 471 commits ahead and 57 behind this integration branch at the time of review). The feature branch's `vendor/rapidraw` gitlink is pinned to `1ffa50dc1d45c9514846c4054d69cab42862db56`, while this branch intentionally pins `rapidraw/` to `2f000f91bd634c4483050b3753e064b8b97a4428`. These are different source snapshots and require a separate upstream audit before any sync.
- Its `integration/rapidraw/humanpro.rs` obtains RapidRAW's cached warped image and shares the process ONNX environment, but runs its own MediaPipe + BiSeNet pipeline. It does not consume RapidRAW's existing face-analysis/segmentation results, so it duplicates infrastructure that this branch has explicitly decided to reuse.
- Its Tauri command returns PNG preview and mask data URLs only. The panel explicitly labels the output as a test preview that is not committed to RapidRAW's adjustment stack or export path. Therefore it is not yet a production retouch integration and does not prove preview/export parity.
- Its LiteRT adapter is useful as an experimental implementation reference, but model execution, resource lifetime, exact preprocessing parity, and output parity still need independent validation against the two bundled ABPN assets. A successful compile or tensor-shape check alone is not image parity.

Decision: do not cherry-pick or merge that branch wholesale. Reuse only isolated, audited AP-specific pieces where they meet this branch's architecture: ABPN must be an additive stage fed by RapidRAW's existing face mask/face data and ultimately participate in the same non-destructive render/preview/export lifecycle. The next native milestone is therefore a reviewed host-side integration patch against the pinned `rapidraw/` tree, not another parallel renderer or preview-only panel. The separate branch's current CI run was still in progress when this audit was recorded; it is not treated as validation for this branch.


## Existing RapidRAW face-retouch integration seam (2026-12-24)

A second source-level review of the pinned host found that face analysis is already cached and shared by the existing face-mask feature. This changes the preferred bridge design:

- `src-tauri/src/ai/commands.rs::cached_face_analysis` reuses `AiState.face_analysis` keyed by the current AI cache key; on a miss it uses the existing EfficientSAM3 face prompt, MediaPipe landmarks and face segmenter.
- `generate_face_mask` consumes that cached `FaceAnalysis` and `compose_face_mask` to produce the existing `faceSkin`, `bodySkin`, hair, eyes, lips and teeth masks. `AiState` is held on the application state, so ABPN must not create another detector/segmenter cache.
- `FaceAnalysis` and `DetectedFace` currently keep landmark geometry and segmentation frames private. The smallest safe host extension is a method in `masks/face.rs` that returns the already-computed face-skin bitmap and per-face crop bounds from the existing analysis. It should not expose internal landmark arrays or re-run detection.
- The user-facing entry point should extend the existing Face AI mask controls in `src/components/panel/right/MasksPanel.tsx` (which already renders `FacePartsIllustration` and selects `faceSkin`) rather than mount a second global HumanPro panel. The existing `AIPanel.tsx` already contains a generic brush Retouch tool; it is not a substitute for ABPN's neural smoothing/blemish stages.
- The current face mask is geometry-aware and the editor's masks/retouch edits follow crop, rotation and perspective changes. ABPN output must be represented as a non-destructive edit in that same lifecycle, with preview and export consuming the same operation. A command that returns an isolated PNG/data URL is only a diagnostic preview and is not sufficient.

### Implementation contract for the next host patch

1. Extend the existing cached face-analysis API to return `FaceSkin` alpha and face crop geometry for the exact current geometry/cache key.
2. Feed that alpha and crop geometry into the AP ABPN engine; preserve the two original TFLite models and AP preprocessing/blending equations. Do not initialize a second MediaPipe or face-segmentation pipeline.
3. Keep ABPN model inference runtime isolated from RapidRAW's ONNX environment; do not modify or fork RapidRAW's shared ONNX session lifecycle merely to attach a new inference engine.
4. Store the resulting retouch operation as a backward-compatible non-destructive edit/sidecar item and run it identically in preview and export. Define cache invalidation from source identity, geometry, mask/face-analysis key, model digests and ABPN parameters.
5. Reuse the existing face-mask UI and translations. Do not add a standalone panel or duplicate adjustment keys unless the host maintainer approves that design.
6. Validate fixed portrait fixtures against AP's Python reference: face-mask overlap, smoothing and blemish intermediate outputs, final pixel error, edge halos, and identical preview/export output. A successful build or inference smoke test is not a visual parity gate.

This is intentionally a small host extension, not a second portrait editor. The pinned upstream repository's contribution guidance asks larger UI/architecture changes to be discussed with its maintainer before implementation; this integration branch therefore keeps the source mapping and patch contract explicit and does not silently rewrite the upstream submodule.



### Render-order constraint verified against RapidRAW technical reference (2026-12-24)

The public RapidRAW v1.7.4 technical reference and the pinned source clarify an important constraint that must be resolved before implementing the ABPN host patch:

- Face-mask analysis sees the unedited, geometry-corrected image converted from linear Rec.2020 to 8-bit sRGB. Lens correction and transform are applied; color/tone edits and retouch edits are not. AI masks then follow later geometry changes through their stored geometry anchor rather than rerunning the models. See [AI & Masks](https://www.getrapidraw.com/docs/technical/ai-and-masks).
- The documented render order places capture sharpening, AI denoise, RapidRes and negative conversion in CPU preparation; then the working copy and masks are uploaded; geometry, retouching, frame and adjustments are processed on the GPU. Preview and export share the rendering lifecycle but use different image resolutions. See [Rendering Pipeline](https://www.getrapidraw.com/docs/technical/pipeline).
- AP's current ABPN implementation consumes 8-bit BGR crops, converts them to RGB float32 in [0,1] for both TFLite models, then blends the generated result through a feathered face alpha. This input domain is compatible in principle with RapidRAW's 8-bit sRGB face-analysis copy, but it is not the same as RapidRAW's internal linear Rec.2020 working image.

Therefore the earlier phrase “feed the face alpha and crop geometry into ABPN” is necessary but not a complete render integration design. The host patch must also establish the pixel-domain and coordinate-space bridge: it must use the exact geometry-corrected sRGB source associated with the cached face analysis, preserve the AP model crop/preprocessing equations, and convert/blend the result back into the correct render stage without applying tone/color edits twice. The preferred solution must be selected by tracing the actual cached geometry-copy and GPU upload/readback APIs in the pinned source, not by inserting ABPN into the GPU adjustment shader or by modifying the original image buffer in place.

Do not reuse RapidRAW's broad face-region bounds as a substitute for AP's square model crop without fixture comparison. The extension API returns face-skin alpha and stable face crop geometry from the same cached analysis, while keeping landmarks and segmentation internals private. The selected first-release order is ABPN before manual live retouch: the AI result and alpha are generated in the same geometry-corrected analysis space, then converted and resampled into the renderer's working-size layer. Manual retouch therefore acts on the combined pixels rather than requiring a separately followed AI mask.


### Concrete geometry-source API traced in pinned host (2026-12-24)

The pinned src-tauri/src/render/preview.rs provides a concrete source for the pixel-domain bridge:

- get_cached_full_warped_image delegates to get_cached_full_warped_image_for_path.
- get_cached_full_warped_image_for_path obtains the prepared base image and runs build_mask_source, caching the result under a key that includes the loaded path and calculate_geometry_hash(adjustments).
- mask_source(..., analysis = true) selects this full warped image path. Face AI commands already call get_cached_full_warped_image, so ABPN can be driven from the exact same geometry-corrected source and cache identity as the existing face analysis.
- EditorRender::prepare separately builds masks for the preview/export dimensions and passes their bitmaps into RenderRequest; it also computes a per-render mask cache key.

This rules out running ABPN on the raw decode or the pre-geometry base_image: that would put its face crops and alpha in a different coordinate space from FaceAnalysis. The selected implementation generates/caches the canonical ABPN result against the full warped source. The renderer consumer patch uploads a premultiplied working-size RGBA16F layer and composites it in the shared GPU render pass after geometry warp/downscale and immediately before `LiveRetouch::encode`. Preview and export use the same operation order and resample the canonical result to their own working sizes. The consumer patch is an implementation artifact; it does not itself produce or attach the layer.

Cache identity for this stage must include the same warped-source key plus the ABPN model digests and ABPN strength/settings. It must not be keyed only by file path, because geometry changes alter the analysis pixels and crop coordinates.


### ABPN/live-retouch order and coordinate-space correction (2026-12-24)

The pinned call chain establishes two different image spaces:

- `RenderSource::pixels` is the prepared base image. Geometry warp and working-size downscale are performed later by `RenderSource::encode` on the GPU.
- AI face analysis is performed on the full geometry-corrected image from `get_cached_full_warped_image_for_path`. `generate_face_mask` composes its FaceSkin mask in this corrected coordinate space. The face regions and mask returned by patch 0001 therefore align with the corrected analysis image, not with pre-warp `RenderSource::pixels`.

The selected product semantics are **ABPN before manual live retouch**: run ABPN on the full geometry-corrected analysis image, premultiply its output by the matching FaceSkin alpha, convert the result to RapidRAW working RGB, and resample the packed RGBA layer to the exact `SourceTransform::working_size` used by the current preview or export. Insert the composite after the GPU geometry warp and working-size downscale, immediately before `LiveRetouch::encode`. Manual Clone/Heal/Liquify/Retouch then operate on the combined image and naturally preserve alignment between the AI result and source.

This avoids the previous incorrect assumption that face analysis and the GPU source layer shared pre-warp coordinates. It also avoids applying the geometry transform twice or separately mapping the ABPN layer through LiveRetouch. Preview and export share the same operation order; they use the same canonical full-resolution ABPN inference result, resampled to their respective working sizes.

The renderer consumer patch has been revised to accept only a working-size layer and composite it before live retouch. It does not create that layer. The native LiteRT inference producer, model download/verification, colour conversion, canonical result cache, and preview/export wiring remain to be implemented. Do not claim the feature is integrated until those pieces and the native build/GPU tests pass.


### RenderSource call-chain and mask-follow verification (2026-12-24)

The pinned source call graph now resolves the open ordering question more precisely:

- `render/preview_worker.rs` builds a `RenderSource` from the prepared preview image, then calls `.retouched(...)`, then passes that source to `EditorRender::prepare`. Preview rendering subsequently enters the shared GPU output path.
- `export/masks.rs` independently creates a full-resolution `RenderSource::edited(...).scaled(...).retouched(...)` and prepares masks for export. The source is then consumed by the same `process_and_get_dynamic_image` / GPU output machinery. This confirms that preview and export have parallel source construction, not separate pixel algorithms.
- `render/source.rs::RenderSource::encode` performs geometry warp and working-size downscale, then the AP consumer patch composites its validated working-size ABPN layer immediately before `LiveRetouch::encode`; only after that does it prepare depth effects and frame transformation. The method `RenderSource::follow` derives a following retouch mapping from the exact patch list and live-retouch space.
- `masks/generation.rs::generate_sub_mask_bitmap` explicitly calls `LiveRetouch::follow` for content-following mask types, including `color`, `luminance`, `match-brush`, and all `ai-*` masks. That behavior remains available for masks that need following, but the selected ABPN layer does not use a separately followed alpha: its premultiplied RGB and alpha are composited before live retouch, so both are spatially transformed together with the image.
- The full warped AI-analysis image comes from `preview.rs::get_cached_full_warped_image_for_path`, keyed by path and geometry hash. It is intentionally a geometry-corrected analysis source, not a post-retouch render. `ai/commands.rs::generate_face_mask` composes the existing cached `FaceAnalysis` against that source.
- `render/gpu/output.rs` calls `source.render(...)` before passing the resulting GPU texture into `GpuProcessor::run`. The additive ABPN consumer seam is within `RenderSource::encode`, immediately before `LiveRetouch::encode`, after geometry warp and working-size downscale. This retains the shared GPU render path and avoids an independent post-export pass.

The selected first implementation contract is now **ABPN before manual live retouch**. Inference consumes the same full geometry-corrected sRGB analysis image used by `cached_face_analysis` and `generate_face_mask`. The ABPN result is blended once through the matching FaceSkin alpha, converted to working RGB, premultiplied, and resampled to the exact `SourceTransform::working_size` for the current preview or export. `RenderSource::encode` composites this working-size layer after geometry warp/downscale and immediately before `LiveRetouch::encode`. Later manual Clone/Heal/Liquify/Retouch therefore modify both the source and ABPN result together. No separate face-alpha-follow pass is required for this stage.

The canonical full-resolution ABPN inference cache must distinguish source identity, geometry hash, face-analysis identity, both model SHA-256 digests, preprocessing version, and ABPN parameters. The preview and export layers are resampled views of that canonical result; neither is baked into `base_image`, the geometry-analysis cache, or the user's original file. This is the chosen product behavior, not an assertion that ABPN sees post-retouch pixels. A post-retouch AI finish would require a separate, deliberately designed GPU readback or GPU-native inference route.

The concrete producer input seam is `compose_face_retouch_input(image, analysis)` from patch 0001. It returns `path_hash`, `source_size`, the composed `FaceSkin` grayscale mask, and per-face `FaceCropRegion` entries (`x`, `y`, `width`, `height`, `face_index`). The ABPN producer converts each region to the engine's face-box convention, runs the two pinned models on the same geometry-corrected analysis image, and uses the returned grayscale mask as the single blend alpha. It must reject a source-size/path-hash mismatch rather than reuse a mask from a different geometry or image.

The renderer consumer patch has been updated to this working-size, pre-live-retouch contract. It still does not create the layer: native LiteRT inference, model download/verification, colour conversion, canonical result caching, preview/export producer wiring, and native GPU validation remain outstanding.


### LiteRT crate/API verification update (2026-12-24)

The upstream LiteRT Rust source manifest currently declares `google-ai-edge-litert` version `0.2.2` (library `litert`); the indexed docs.rs page surfaced during this audit still identifies itself as `0.1.5`, so published-crate availability/version must be confirmed from crates.io before pinning. The current upstream `main` API source supports `LiteRTModelExecutor::from_file`, `signature_runner(SignatureIndex::DEFAULT)`, index-based `set_input(InputOutputIndex::from(0), ...)`, `run()`, and `get_output(InputOutputIndex::from(0), ...)` with reusable buffers. Use the published API version only after checking the matching crate release and target build requirements:

- The high-level route is `LiteRTModelExecutor::from_file(...)` followed by `signature_runner(SignatureIndex::DEFAULT)`, `set_input(InputOutputIndex::from(0), ...)`, `run()`, and `get_output(InputOutputIndex::from(0), ...)`. AP's Python loader addresses tensors by detail index, so do not assume named `serving_default` tensors. The runner retains reusable input/output buffers; the API also provides typed output locks. This is a better adapter boundary for two persistent ABPN sessions than allocating low-level tensor buffers for every face.
- The API also exposes lower-level `Environment`, `Model`, `CompiledModel`, `Options`, and `TensorBuffer`. Hardware selection is explicit through `Options::create_with_accelerator(LiteRtHwAccelerator::Cpu/Gpu/...)`; requesting GPU is not proof that a supported delegate actually executed the ABPN graph.
- The inspected build script pins LiteRT C++ SDK 2.5.0 and requires Clang and CMake. Its target matrix is explicit: Android arm64/x86_64, Linux arm64/x86_64, macOS arm64, and Windows x86_64. It does not list macOS Intel, Windows ARM64, or Linux x86; do not claim those targets are supported by this crate snapshot.
- Optional `metal`, `opengl`, and `webgpu` crate features select LiteRT accelerators for the supported platform combinations. These are LiteRT inference delegates and remain distinct from RapidRAW's wgpu rendering pipeline. ABPN inference acceleration must be reported separately from image compositing/render acceleration.

Sources inspected: [official LiteRT Rust package manifest](https://github.com/google-ai-edge/LiteRT/blob/main/litert/rust/Cargo.toml), [build target selection](https://github.com/google-ai-edge/LiteRT/blob/main/litert/rust/build/build.rs), [public Rust API](https://github.com/google-ai-edge/LiteRT/blob/main/litert/rust/src/lib.rs), and [CompiledModel implementation](https://github.com/google-ai-edge/LiteRT/blob/main/litert/rust/src/compiled_model.rs). The official getting-started guide confirms Cargo, Clang and CMake prerequisites: [LiteRT setup](https://developers.google.com/edge/litert/overview).

The current upstream Rust `build.rs` adds a deployment constraint that must be treated as a release gate: it downloads the LiteRT C++ SDK v2.5.0 and the platform's `libLiteRt` shared runtime into Cargo's build output, then links the crate against that dynamic library. The crate build script does not copy that shared library into the Tauri application bundle. The application packaging step must explicitly stage the matching runtime beside/in the app's supported loader path (and any selected accelerator library); a successful Cargo link alone is not a distributable application. The same build script invokes CMake with `clang` and `clang++`, and requires both the CMake and Clang toolchain to be present.

The source-level target matrix is narrower than the general LiteRT product platform list: CPU builds are explicitly mapped for Android arm64/x86_64, Linux arm64/x86_64, macOS arm64, and Windows x86_64. Optional delegate mappings in this crate snapshot are Android OpenGL, Linux/Windows WebGPU, and macOS Metal. macOS Intel, Windows ARM64 and Linux x86 are not mapped. These are crate build-script constraints, not a statement that the broader LiteRT runtime cannot support other platforms. For the first AP native prototype, CPU is the least risky baseline; GPU inference can be evaluated only after packaging and per-device delegate validation.

This source/API verification narrows the adapter design but does not validate either AP model. Still outstanding: download and inspect the exact two model artifacts, confirm their signatures/tensor names/shapes/types and operator coverage with LiteRT 2.5.0, then run fixed-image numerical parity against the AP Python reference. Do not add a production Rust dependency or claim ABPN inference works until those checks and a native build pass.

The Python ABPN engine now exposes `model_abi()`, reporting the runtime-observed input/output tensor names, indices, shapes, dtypes, and SignatureDef list when the interpreter exposes it. The `--self-test-abpn-runtime` report writes this ABI as JSON after a real synthetic inference pass. This is the diagnostic gate for deciding whether the Rust adapter can use `SignatureRunner` or must use a lower-level subgraph/tensor route. The unit test covers the metadata contract with fake interpreters; only a self-test against the pinned model files can establish their actual signature metadata.



### ABPN model artifact and operator audit (2026-12-24)

The upstream Hugging Face model card for `ellyxeo/skin-retouch-gpu` now confirms the exact model ABI at the graph level:

- Smoothing asset: `skin-smooth-512-gpu.tflite.gz`; input `[1,512,512,3]` RGB in 0..1; output `[1,512,512,3]` blend layer in 0..1; decompressed TFLite SHA-256 matches the AP manifest.
- Blemish asset: `skin-blemish-768-gpu.tflite.gz`; input `[1,768,768,3]` RGB in 0..1; output `[1,768,768,1]` blemish probability; decompressed TFLite SHA-256 matches the AP manifest.
- Both graphs are NHWC float32 and the model card lists only `CONV_2D`, `CONCATENATION`, `MAX_POOL_2D`, `RESIZE_*`, `PAD`, `LEAKY_RELU`, `LOGISTIC`, `MUL`, and `SUB`. It reports that the graphs can run on the LiteRT GPU delegate.
- The model card documents the same smoothing blend equation used by AP and blemish threshold behavior (0.35–0.5 soft transition). It states that no inpainting network or skin-segmentation graph is included; AP's Telea fill and RapidRAW's existing face mask therefore remain separate host-side responsibilities.
- The published conversion report claims 86 dB PSNR and maximum absolute difference 0.0014 against the original PyTorch FP32 model. This is model-conversion evidence, not proof of AP's full image pipeline parity.

Source: [upstream model card and artifact metadata](https://huggingface.co/ellyxeo/skin-retouch-gpu?library=litert).

The model card alone does not publish tensor names or SignatureDefs. This gap has since been closed for the AP-pinned model files by the real LiteRT Python runtime self-test; see **ABPN runtime ABI validation (2026-12-25)** below. This does not yet validate the Rust crate/runtime or establish native application inference.



### Exact face-crop seam verified in pinned RapidRAW source (2026-12-24)

The pinned `src-tauri/src/masks/face.rs` confirms that `face_region(&DetectedFace, width, height)` already computes the bounded, rotated per-face crop rectangle from the cached face center, angle, size and crop margins. `face_parts_mask` uses that same rectangle to build the face-part mask. These values are currently private implementation details; `DetectedFace` exposes neither the geometry nor its segmentation arrays.

The minimal host API should therefore live beside `compose_face_mask` and operate on the existing `FaceAnalysis`:

- Return the full-resolution `FaceSkin` alpha using the existing face analysis and mask composition logic.
- Return one bounded crop rectangle per detected face by calling the existing `face_region`; do not expose landmarks, internal segmentation grids, or `DetectedFace` fields.
- Include the analysis `path_hash` and source dimensions in the result so callers can reject stale or mismatched crops.
- Validate non-empty, in-bounds rectangles and preserve face ordering. ABPN must still apply its own square crop/preprocessing geometry inside each returned bound; the broad rectangle is not itself the model crop.

The existing `generate_face_mask` path already has the right cached `Arc<FaceAnalysis>` in scope. Patch 0001 adds the narrow helper there without another detector, segmentation pass, or global cache. It remains an AP-owned patch artifact applied to the pinned submodule by CI; it is not an upstream RapidRAW change.

The render-side seam is now represented by patch 0003: an optional working-size ABPN layer is attached to `RenderSource` and composited inside `RenderSource::encode` after geometry warp/downscale, immediately before `LiveRetouch::encode`. The existing Tauri face-mask command does not yet attach this layer; preview/export producer wiring remains outstanding. The separate `RenderSource::follow` mask path is not part of this chosen ABPN ordering.



### Host patch artifact — face-analysis retouch input (2026-12-24)

A minimal source patch is now tracked at `patches/rapidraw/0001-face-analysis-retouch-input.patch`. It adds:

- `FaceCropRegion` with stable face index and exclusive-edge pixel bounds.
- `FaceRetouchInput` carrying the cached analysis key, source dimensions, existing composed `FaceSkin` alpha and the per-face regions.
- `compose_face_retouch_input(image, analysis)`, which reuses `face_region` and `compose_face_mask`; it does not call detection, landmarks or segmentation.

This is deliberately a host patch artifact, not a modification to the RapidRAW upstream repository or the AP submodule gitlink. Apply/check it against the pinned source with:

```bash
git -C rapidraw apply --check ../patches/rapidraw/0001-face-analysis-retouch-input.patch
git -C rapidraw apply ../patches/rapidraw/0001-face-analysis-retouch-input.patch
```

The face-analysis input patch has been reviewed against the pinned source context. The renderer consumer is now separately implemented in `0003-abpn-rendersource-composite.patch`: it adds a non-destructive optional layer to `RenderSource`, validates its working dimensions and pixel values, includes its revision in the render key, and composites it before live retouch. These patches remain AP-owned artifacts applied by CI to the pinned RapidRAW checkout; they do not modify the upstream RapidRAW repository. The producer, cache, preview/export attachment, and native LiteRT runtime remain outstanding.


### Investigated alternative: followed face-alpha (2026-12-24)

The source inspection below records a viable alternative mask-follow mechanism. It was superseded by the selected premultiplied-RGBA layer composited before live retouch, and is retained only as implementation reference:

- `RenderSource::follow()` calls `LiveRetouch::following(self.patches)`; `LiveRetouch::following` rebuilds the same visible patch operations in `self.space.following()`, whose pixel mode is `Mask`. This is not used by the current ABPN consumer patch.
- `LiveRetouch::encode` copies its input texture with `lv_copy` and applies the operation list in order. In mask mode, the existing operation construction suppresses the tonal `Retouch` operation; mask-specific fill/removal handling remains in the existing code.
- The `lv_copy` shader copies the sampled RGBA value unchanged. Clone/Liquify and the other image operations preserve the channels while applying their spatial mapping. A separate followed-mask implementation could therefore use an R32Float texture and read the red channel of its RGBA16F result; this convention would require explicit tests if that alternative were ever selected.
- `ComputeEncoder::map` already uploads an `&[f32]` into a caller-selected texture format, `texture` allocates pooled GPU targets, and `run` dispatches existing compute pipelines. These APIs are background for the alternative route, not dependencies of patch 0003's RGBA layer upload.

This confirms a possible mask-follow mechanism, but it is not used by the selected ABPN-before-live-retouch design. The renderer layer representation and GPU composite kernel are present in patch 0003. Still outstanding are the native LiteRT producer, canonical result cache, preview/export attachment, and validation for no-face, multiple faces, geometry changes, manual retouch, and preview/export parity. Do not describe the end-to-end feature as integrated until those parts and native builds pass.


### ABPN runtime ABI validation (2026-12-25)

The HumanPro CI job ran the pinned model files through the LiteRT interpreter and completed a synthetic inference successfully. The uploaded `abpn-runtime-abi.zip` report records `status: OK`, output shape `[160,160,3]`, and output dtype `uint8`.

Runtime-observed SignatureDef and tensor metadata:

| Model | Input | Output | Signature |
| --- | --- | --- | --- |
| Smoothing | `image`, index 0, `[1,512,512,3]`, float32 | `output`, index 78, `[1,512,512,3]`, float32 | `serving_default` |
| Blemish | `image`, index 0, `[1,768,768,3]`, float32 | `output`, index 76, `[1,768,768,1]`, float32 | `serving_default` |

Both models therefore expose a `serving_default` signature with the expected input name and graph dimensions. The output tensor indices differ (78 and 76); an adapter must use the actual signature mapping or runtime-discovered output index, not assume output index 0. The Python smoke test establishes that these exact pinned files load and execute in the Python LiteRT runtime. It does **not** establish that the official Rust crate 0.2.2 can load them, that all operators are supported by its selected delegate, or that its numerical outputs match the Python reference.

The RapidRAW integration CI run `51672787062` also completed successfully on this branch: the pinned-host patches applied, Rust formatting and `cargo check` passed, and the targeted `abpn_layer_tests` passed. Those tests validate the renderer consumer's layer invariants and cache-key behavior; they do not test a native ABPN producer or end-to-end preview/export.

**Remaining native gates:** verify the exact crate release against the selected API, run both pinned models with the Rust LiteRT runtime (CPU first), compare intermediate and final pixels against the Python reference on fixed fixtures, then implement the producer/cache and attach the canonical result to both preview and export `RenderSource` paths. The current native GPU compositor is a tested consumer only; no inference layer is attached by the application yet.


### LiteRT native build and packaging audit (2026-12-25)

A direct inspection of the current upstream Rust package manifest, public API source and build script confirms:

- The source manifest declares crate version `0.2.2`, library name `litert`; the public source includes `LiteRTModelExecutor` and `SignatureRunner`, with signature inputs/outputs addressable by name or signature-local index. The older docs.rs search result still reported 0.1.5, so the exact published registry release must be pinned and checked before adding the dependency.
- The build script pins the LiteRT C++ SDK to `2.5.0`, downloads the C++ SDK archive and the target-specific shared runtime, and builds the C++ SDK through CMake. It checks for `cmake` and `clang`, then configures both `clang` and `clang++`.
- The Rust crate links `libLiteRt` dynamically. The build script places the downloaded runtime in its Cargo build output / SDK root and emits a native link search path, but the inspected script does not install that shared library into a Tauri app bundle. Runtime packaging and loader-path validation are therefore mandatory before shipping.
- Explicit CPU target mappings: Android arm64/x86_64, Linux arm64/x86_64, macOS arm64, Windows x86_64. Optional delegate mappings: Android OpenGL, Linux/Windows WebGPU, macOS Metal. No mappings are present for macOS Intel, Windows ARM64 or Linux x86 in this source snapshot.

Sources: [LiteRT Rust Cargo manifest](https://github.com/google-ai-edge/LiteRT/blob/main/litert/rust/Cargo.toml), [public Rust API](https://github.com/google-ai-edge/LiteRT/blob/main/litert/rust/src/lib.rs), [Rust build script](https://github.com/google-ai-edge/LiteRT/blob/main/litert/rust/build/build.rs), [official LiteRT setup](https://developers.google.com/edge/litert/overview).

Decision: do not add `google-ai-edge-litert` to the product dependency graph yet. First confirm the exact crates.io release/source match, then prototype a CPU-only model runner in CI, validate model output parity, and prove that the linked runtime is included and loadable from a packaged Tauri build. This avoids mistaking a successful development build for a deployable ABPN integration.


### Native Rust LiteRT execution (2026-12-25)

The isolated `integration/litert-rust-smoke` crate is pinned to the published `google-ai-edge-litert = 0.2.2` release. CI successfully built it against the upstream LiteRT 2.5.0 native SDK and ran both checksum-pinned ABPN flatbuffers using the CPU accelerator. The run log confirms XNNPACK CPU registration and successful `serving_default` execution:

- Smoothing: 786,432 input and output float elements; output range on the constant-0.25 smoke input: approximately `[0.493120, 0.503658]`.
- Blemish: 1,769,472 input elements and 589,824 output elements; output range on that same smoke input: approximately `[0.000001, 0.001187]`.

This proves the published Rust crate can load and execute both exact model files on the CI Linux x86_64 CPU target. The test deliberately runs CPU only; LiteRT's optional GPU delegate libraries were not present in the hosted runner, and no GPU inference claim is made.

A follow-up CI gate saves the Rust float outputs and runs the same deterministic patterned input through the Python LiteRT interpreter, comparing tensors with `rtol=1e-4` and `atol=1e-5`. It passed in CI run `51800009381` on commit `ed75b2286315f20a8666dfcfb6fefc26efda3328`: both models reported `max_abs_error=0` and `mean_abs_error=0` against Python LiteRT 2.5.0. This validates exact CPU backend output parity for that synthetic fixture, not representative photographic quality. It does not validate AP preprocessing, BGR/RGB conversion, image resizing, face crops, masks, compositing, or final retouch pixels.


### Native LiteRT CPU parity gate passed (2026-12-25)

CI run [51800009381](https://github.com/stmastering/AP/actions/runs/51800009381) completed successfully for commit `ed75b2286315f20a8666dfcfb6fefc26efda3328`. The native Rust runner built against the pinned `google-ai-edge-litert` 0.2.2 crate and LiteRT 2.5.0 SDK, loaded both checksum-verified ABPN models, and executed them with the CPU/XNNPACK accelerator. The Python LiteRT 2.5.0 comparison reported `max_abs_error=0` and `mean_abs_error=0` for both smoothing and blemish outputs on the deterministic patterned input. Windows lint/tests and the Python ABPN runtime job also passed in the same run.

This closes the native runtime loading and synthetic CPU backend parity gates. It does not establish image-quality parity or GPU inference. The next required gate remains the host-side RapidRAW producer/cache integration and full preview/export validation using fixed portrait fixtures, masks, geometry changes, and ABPN compositing.
