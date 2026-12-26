# AP architecture adaptation from RapidRAW

## Decision and boundary

AP is an independent portrait-editing application. RapidRAW is the reference implementation for editor interaction patterns and image-pipeline architecture; AP does not run inside RapidRAW, depend on its runtime, or turn the RapidRAW repository into the AP application.

The inspected RapidRAW reference is pinned to commit `2f000f91bd634c4483050b3753e064b8b97a4428`. Its relevant architectural areas are:

- `src/components/views/EditorView.tsx`, `src/components/panel/Editor.tsx`, `src/components/panel/editor/ImageCanvas.tsx`: editor workspace, canvas and panel composition.
- `src/store/useEditorStore.ts`, `src/utils/editHistory.ts`: centralized editor state and history.
- `src-tauri/src/render/source.rs`, `render/preview.rs`, `render/preview_worker.rs`: immutable render source, preview preparation and asynchronous render orchestration.
- `src-tauri/src/render/gpu/processor.rs`, `render/gpu/pipelines.rs`, `render/gpu/fallback.rs`: GPU processing and fallback boundaries.
- `src-tauri/src/masks/*`: mask data, generation, transforms and anchoring.
- `src-tauri/src/export/*`: export settings, geometry, encoding and task execution.
- `src/components/adjustments/*`: grouped adjustment controls.

These are design references, not a requirement to copy the Rust/React/Tauri stack into AP. AP remains PySide6/Python unless a separately reviewed technical decision changes that.

## Architecture mapping: RapidRAW -> AP

| RapidRAW concept | AP implementation / target | Adaptation |
|---|---|---|
| EditorView + Editor panels | PySide6 MainWindow and dedicated widgets | Keep AP branding and portrait workflow; split the current large `app.py` into toolbar, canvas, side panels, filmstrip and status/job widgets. |
| ImageCanvas viewport | Dedicated AP image viewport | Keep zoom/pan and cached display bitmap; add explicit viewport state, fit/fill/100% and compare modes without coupling it to processing workers. |
| useEditorStore | AP EditorSession / document controller | One authoritative selected document, edit recipe, preview generation, active tool, compare state and job state. Widgets observe/update this state rather than owning duplicate settings. |
| editHistory | Versioned AP edit history | Store recipe snapshots and named operations; undo/redo must not mutate source pixels. |
| RenderSource + SourceTransform | AP immutable source + explicit render context | Separate decoded source, orientation/geometry transform, working resolution and output resolution. Keep coordinate-space conversions explicit for masks and AI results. |
| preview_worker | AP RenderCoordinator using QThreadPool/QRunnable or dedicated workers | Debounce slider changes, cancel/supersede obsolete generations, reject stale results by document and generation IDs. Keep all widget updates on the Qt main thread. |
| GPU processor + fallback | AP processing backend abstraction | Keep current OpenCV CPU/CUDA detection; isolate GPU-capable operations and preserve CPU fallback. Do not claim neural GPU execution based only on OpenCV CUDA availability. |
| masks modules | AP mask package | Represent masks independently from generated image layers; carry source/analysis/working/output coordinate transforms and feathering metadata. |
| export tasks | AP ExportService | Render from immutable original pixels using the same ordered recipe as preview, at full output resolution and bounded memory. |
| LRU / render caches | AP versioned preview and intermediate caches | Cache keys include source identity, recipe/operation parameters, model hashes, geometry, target dimensions, backend-relevant settings and pipeline version. |

## AP current state observed

- `src/humanpro/app.py` is the main PySide6 application and currently contains substantial UI, worker and batch orchestration code.
- `EditRecipe` is already a frozen, validated, versioned data object. Version 1 covers portrait retouch, LUT, tone, denoise and sharpening settings, but not yet a complete generic transform/mask/tool stack.
- `SessionPreviewCache` stores face masks, AI preview pixels and face boxes in a session-only disk cache. It currently clears its cache directory at startup.
- `image_ops.py` already contains tiled full-resolution processing and masked blending.
- `compute_backend.py` provides OpenCV CUDA detection with CPU fallback. This does not imply that MediaPipe or LiteRT inference is running on GPU.
- `BatchWorker` performs sequential export in a worker, which is a useful memory-bounded baseline.
- Existing preview workers use generation identifiers in several workflows; this should become a single documented render-coordination contract.

## First selective-reuse audit (2026-12-25)

The first comparison of AP's current code with the pinned RapidRAW source identifies these candidates:

| Priority | Candidate | AP baseline | RapidRAW reference | Decision |
|---|---|---|---|---|
| 1 | RAW decode/develop | `image_io.py` currently returns 8-bit BGR; NEF/NRW/RAF prefer embedded JPEG previews, and other supported RAW formats use rawpy/LibRaw. This preserves camera rendering in some cases but does not give AP a unified high-bit-depth develop pipeline. | `src-tauri/src/decode/raw_processing.rs`, `decode/develop.rs`, `decode/demosaic.rs`, metadata and color-space modules. The implementation uses rawler plus substantial in-project processing. | Highest-value investigation. Audit rawler license/API and the exact module dependency closure. Prototype full-resolution linear/high-bit-depth decode behind an AP `RawDevelopBackend`; keep existing decoder as fallback until camera fixtures and color parity pass. |
| 2 | Color management / working space | `tone_engine.py` and `lut_engine.py` operate on 8-bit BGR/sRGB data. The recipe has no explicit input/output profile or working-space contract. | `render/color_space.rs`, `render/agx.rs`, HDR and output conversion paths; the renderer works in a wider Rec.2020-based space. | High value, but not a drop-in port. First define AP's float/linear pixel contract and profile metadata; then port/test transfer curves, gamut handling and tone mapping independently. |
| 3 | GPU image pipeline | `compute_backend.py` only detects OpenCV CUDA and accelerates a limited set of OpenCV operations. AP's renderer is currently a Python/NumPy/OpenCV sequence. | `render/gpu/processor.rs`, `render/gpu/pipelines.rs`, `render/gpu/compute.rs` and WGSL shaders. | Strategic candidate. Keep it behind an AP-owned native render service; do not make the PySide6 UI depend on RapidRAW's private Tauri `AppState`. Establish CPU reference fixtures before moving operations to wgpu. |
| 4 | Preview scheduling/cache | AP now has `RenderRequest`, `RenderCoordinator` and generation-safe bounded cache. | `render/preview.rs`, preview workers and render-stage cache. | Reuse patterns selectively; AP already has a working foundation. Compare cancellation, cache keys and stage invalidation before replacing anything. |
| 5 | Masks and face analysis | AP has its own MediaPipe/ABPN path and soft masks. | `masks/face.rs`, `masks/ai.rs`, cached face analysis and mask composition. | Reuse proven mask semantics only after AP fixture comparisons. ABPN remains an AP-specific additive retouch stage; do not create duplicate face detection without evidence it is needed. |

### RAW module extraction gate

The RapidRAW RAW implementation is not a single standalone file: `raw_processing.rs` imports the decoder, demosaic, develop, white-balance, camera-match, hot-pixel, metadata, color-space, geometry and image modules. Do not copy this file alone or assume that `rawler` by itself reproduces RapidRAW's output. Before implementation:

1. Build the transitive dependency map and review each crate/file license.
2. Identify the smallest reusable decode/develop boundary and expose an AP-owned interface.
3. Preserve RAW source metadata, camera white balance, orientation, highlight headroom and embedded preview as separate concepts.
4. Add a camera fixture matrix (Canon CR2/CR3, Nikon NEF/NRW, Fujifilm RAF, DNG where available) with documented decode outputs.
5. Compare against trusted reference renders and test clipping, color, detail, orientation and memory on 24–45 MP files.
6. Keep the existing decoder path available until the new backend passes the acceptance gate.

**Current recommendation:** investigate RAW decode/develop first because AP currently falls back to embedded JPEG for several camera families and collapses the image into 8-bit BGR before editing. This is a technical priority for an audit/prototype, not permission to replace the current path before quality and licensing gates pass.

## Target AP layers

1. **Presentation** — PySide6 widgets only: workspace, canvas, tool panels, filmstrip, dialogs and job/status UI.
2. **Application/session** — active document, selection, recipe, undo/redo, job lifecycle, import and export commands.
3. **Document and recipe** — immutable source reference, metadata, orientation, versioned non-destructive edit recipe and coordinate transforms.
4. **Render orchestration** — preview/export requests, debouncing, generation IDs, cancellation, priority and cache lookup.
5. **Image pipeline** — decode/develop, orientation and geometry, working-space conversion, classical adjustments, masks, compositing, output conversion and encoding.
6. **Portrait AI** — face analysis, FaceSkin parsing/masks, ABPN smoothing and blemish layers. AI outputs enter the same AP compositing pipeline as other image layers.
7. **Compute/runtime** — CPU/OpenCV CUDA and model runtimes behind explicit capability checks and safe fallback.

## Render-order contract

The intended pipeline is:

1. Decode the original into a canonical source representation; never overwrite it with preview pixels.
2. Apply orientation and geometry in a declared coordinate space.
3. Build display/analysis proxies from the appropriate geometry-corrected source.
4. Generate or retrieve face analysis, semantic masks and AI layers. Record the source geometry and model/pipeline versions used.
5. Evaluate the non-destructive recipe in a deterministic order.
6. Composite generated layers through their masks exactly once.
7. Produce preview at viewport-appropriate resolution; use lower quality only while interaction is active.
8. For export, repeat the same recipe against original-resolution data, using tiles/halos where required, then encode the requested output.

The exact ordering of color transforms, portrait AI and geometry-dependent effects must be made explicit in the render recipe before implementation. Preview and export may differ in resolution/quality, not in semantic operation order or parameter meaning.

## Implementation sequence

### Phase A — stabilize the architecture without changing the product stack
- Introduce a document/session object that owns source identity, recipe and generation counters.
- Extract canvas, top toolbar, left/right panels, filmstrip and job/status areas from `app.py`.
- Introduce a render request/result contract shared by preview and export.
- Add tests for stale-result rejection, cancellation, recipe snapshots and deterministic cache keys.

### Phase B — unify image processing
- Make the operation order explicit and versioned.
- Centralize coordinate transforms used by preview, masks, AI crops and export.
- Route preview and export through the same pipeline entry point with different quality/output settings.
- Add cache invalidation for source, geometry, recipe, model hash and pipeline version.

### Phase C — editor capabilities inspired by RapidRAW
- Add robust undo/redo over recipe snapshots.
- Add before/after split and side-by-side modes.
- Add non-destructive crop/rotate/flip and adjustment groups.
- Add mask inspection/overlay and per-operation enable/disable.
- Add a prioritized background job tracker and bounded cache policy.

### Phase D — acceleration and quality
- Profile each operation before moving it to GPU.
- Keep GPU acceleration behind capability checks and CPU parity tests.
- Validate preview/export pixel agreement within documented tolerances.
- Benchmark memory and latency on representative 24–45 MP portrait files.

## Licensing and reuse

Project direction approved by the AP owner: AP may selectively reuse and adapt proven RapidRAW source modules, algorithms and implementation techniques to improve AP. This approval does not mean importing the RapidRAW application wholesale, replacing AP's product identity, or adopting its UI as AP's interface.

RapidRAW is licensed under AGPL-3.0. Every reused file/module must be reviewed for its exact license and provenance; preserve copyright headers and notices, record source commit and modified files, and assess AGPL obligations for the resulting combined/distributed product before shipping. The project owner's approval does not waive third-party license terms. Do not copy assets, icons, artwork, translations or UI components unless their individual rights and intended use are also checked.

Keep RapidRAW pinned as a reproducible source/reference for audits and selective extraction. A selected module may become an AP-owned adapted module or a maintained integration layer after its dependencies, build impact, API boundary and license obligations are documented. Do not add a wholesale RapidRAW application/runtime dependency merely for convenience.
