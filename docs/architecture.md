# AP architecture

## Active Rust application and migration boundary

The active desktop application is Tauri 2 + React + TypeScript. The Python/PySide6 implementation described in the historical sections below is a legacy behavioral reference and must not be presented as the active UI or backend. Keep it until feature parity, model/runtime provenance, and release migration are explicitly validated; do not install its dependencies into the Rust release by default.

Current runtime paths:
- Tauri frontend invokes `humanpro-desktop` commands over Tauri IPC.
- `open_image_path` decodes raster images with `humanpro-imaging` and RAW images with `humanpro-raw`.
- Raster and RAW inputs are decoded into linear sRGB and converted to a documented linear-light Rec.2020 D65 working buffer before entering `DocumentStore`. The PNG preview explicitly converts Rec.2020 back to linear sRGB, then encodes sRGB8 at the display boundary. Bradford XYZ white-point adaptation primitives are available in `humanpro-imaging`; interactive Kelvin/tint integration remains a follow-up.
- The separate egui editor in `humanpro-ui` owns the richer `EditState`, preview cache, AI-mask/retouch orchestration, and current GPU develop integration.
- `humanpro-gpu` currently accepts only packed RGB8 `PixelBuffer`; it is not yet the Tauri rendering backend. The linear Tauri decode change does not imply HDR GPU processing is complete.
- `humanpro-ai`, `humanpro-models`, `humanpro-storage`, and `humanpro-batch` are workspace components; inclusion in the workspace alone does not mean they are wired into the Tauri application lifecycle.

Target convergence:
1. Keep React/Tauri as the sole desktop shell. Move editor behavior into reusable application services, not a second UI.
2. Extract document lifecycle, edit state, history, render scheduling, and cancellation from the egui UI into a UI-independent application layer.
3. Make the render graph consume immutable source pixels and typed stage outputs. The canonical develop representation is linear-light float data; sRGB8 is only an explicit import/display/export boundary.
4. Add a linear WGPU path and make stage-cache storage type-aware before connecting the render graph to Tauri.
5. Keep AI inference as a separate stage provider whose masks/results enter the same graph with explicit model/runtime fingerprints.
6. Use proxy/ROI/tile execution for interactive work and re-render from the immutable original for full-resolution export.

Do not remove the egui implementation, Python reference, or duplicate runtime dependencies until the Tauri path has feature parity and CI exercises the same end-to-end workflows.

## Migration invariants

- RAW decode must use `RawDecoder::decode_linear`; never route RAW through the legacy RGB8 method before develop.
- Camera/working/display color spaces must be explicit. The active Tauri document buffer is linear Rec.2020 D65; RAW decoding currently uses Rawler's extended-range linear sRGB output before conversion. `RawOutputProfile::Camera` is not considered implemented until camera primaries and profile behavior are validated. ICC input/output profile management remains pending.
- Intermediate render stages must not clamp HDR values to 0..1. Clipping/tone mapping belongs at a named output transform.
- Cache keys include source identity, upstream stage keys, parameters, profile, and implementation/version fingerprints.
- UI IPC carries document identifiers, parameters, progress, and bounded preview payloads; do not serialize full-resolution float frames as JSON.
- Preserve the existing AI retouch implementation and model/license metadata while extracting its orchestration from the egui view layer.

---


## Product direction
Independent local-first Windows portrait editor. FaceApp is used only as a public feature-category benchmark; no proprietary code, visual assets, branding or weights are reused. Visual direction: restrained dark graphite photo-editor workspace, with only essential controls.

## Layers
- UI (PySide6): image preview, single-image controls, batch queue and export.
- Application services: image document lifecycle, batch job orchestration and non-destructive edit state.
- Processing: MediaPipe Face Landmarker + LiteRT inference, with OpenCV retouch and deformation operations.
- Model registry: manifest, file hashes, input/output contracts, runtime and license metadata.
- Research: reproducible metrics, fixed test sets with consent, benchmark CSVs.

## High-resolution image pipeline (24–45 MP target)
- Keep the decoded source immutable; do not resize the document for final export.
- Generate a display proxy with a maximum edge of 1536 px. Interactive controls operate on this proxy.
- Full-resolution retouch runs in bounded 1024 px tiles with a context halo. The fused tile path filters and blends directly into the output, avoiding a second full-size smoothed image and full-frame float intermediates.
- Preview analysis and display use a 1024 px maximum-edge proxy; the original-resolution document remains immutable and is used again for export. Face/person masks are generated on the proxy and mapped to original coordinates for final rendering.
- Compute backend detection supports CPU everywhere and OpenCV CUDA when a CUDA-enabled OpenCV build is installed. The fused bilateral retouch tiles and image resizing use CUDA when available; the default PyPI OpenCV wheel is generally CPU-only. MediaPipe/LiteRT inference remains on its supported runtime device and falls back safely to CPU. GPU neural inference is not claimed unless that runtime exposes a validated Windows GPU delegate.
- Export re-runs the selected parameters against original-resolution pixels.
- A 45 MP 8-bit BGR source alone occupies about 129 MiB; source, output and codec buffers add to peak RAM.
- Batch processing is sequential and uses one source/output pair at a time to bound memory.
- Batch export runs in a worker thread and processes one source/output pair at a time. Single-photo full-resolution export runs in a worker thread. Persistent schedules, pause/resume, job recovery and a disk-backed tile cache remain planned.
- RAW import is a separate decode/develop stage. Never silently treat camera RAW as an ordinary 8-bit image.

## RAW and camera compatibility
- Planned RAW adapter targets Nikon NEF/NRW and Canon CR2/CR3. Decoder selection and redistribution require license review.
- Test by exact camera body, firmware, RAW compression mode, bit depth and sample files. No broad compatibility claim until tested.
- Nikon HE/HE* is a distinct compatibility case; do not infer support from standard NEF.
- Preserve the original RAW file and record develop parameters, white balance and output color profile in the edit recipe.
- RAW decoder, wrapper and redistributed binaries each require license and packaging review before release.

## Current UI and batch workflow
- Single-photo open, preview, before/after, effect strength and full-resolution export.
- Multi-select raster photo import into a horizontal thumbnail filmstrip, file drop from Explorer, internal drag-reordering, output-folder selection and sequential export.
- The filmstrip is an immediate batch queue, not yet a persistent calendar/clock scheduler.
- UI uses a dark neutral palette and essential buttons only; Lightroom is a visual mood reference, not a source of assets or copied UI.

## Planned stages
- M0–M1.6: application foundation, UI, classical masked retouch, proxy preview and horizontal batch filmstrip.
- M2: pinned model registry and LiteRT runtime integration (face detection/landmarks are now active).
- M3: semantic face parsing, defect maps and region-specific masks.
- M4: texture-preserving skin retouch, presets, undo/redo and recipe JSON.
- M5: validated Nikon/Canon RAW adapter, benchmark suite and Windows release.

## Model policy
Every model entry must record source, code license, weight license, training dataset, pinned revision, SHA-256, runtime, input/output tensor contract and usage verdict. Unknown fields remain TODO(verify). Android ELF .so files are not treated as Windows libraries.

## Non-destructive document model
Original pixels are retained. Effect parameters are stored separately and re-rendered from the original. Future recipe schema uses normalized coordinates [0,1], versioned operations and deterministic parameters.

## Quality and reproducibility
Record app version, model/runtime versions, model hashes, seed, device and processing parameters. Evaluate identity similarity, LPIPS/SSIM, perceptual quality and landmark stability when suitable reference implementations and permissions are established.


## Face-aware retouch and viewport

- MediaPipe Tasks Face Landmarker runs locally on a maximum 1280 px analysis proxy. Its task bundle includes face detection and 478 facial landmarks; the adapter returns a feathered face-oval mask.
- Eye, eyebrow and lip landmark regions are removed from the smoothing mask. The mask is resized to source resolution for full-resolution export.
- Body Reshape and person segmentation are excluded from the product; the LiteRT runtime remains required for ABPN skin retouch.
- The current effect is OpenCV bilateral smoothing blended through a geometric face-oval mask. It is not semantic skin parsing or neural inpainting.
- The active runtime model assets are bundled in the Windows package and verified against pinned SHA-256 hashes. Source runs can download missing assets into `%APPDATA%\\AP\\models`.
- Separate BlazeFace/FSSD detector files are not needed while Face Landmarker is used: its task bundle already performs face detection and returns dense landmarks. A separate `contours.tfl` is likewise redundant for the current geometry adapter. The supplied archive does not include a verified semantic skin parser. `retouch.tflite` remains disabled until its model card, license and tensor contract are verified.
- Mouse wheel scales the preview from 10% to 800%; left-drag pans the image.


## Responsive preview pipeline

- The selected photo is decoded into a bounded preview proxy (maximum edge 1024 px) and shown immediately.
- Face detection, mask construction, and one maximum-strength bilateral preview are computed by a dedicated QThread worker. Older preview jobs are cancelled when a newer image is selected; generation IDs prevent stale results from replacing the current photo.
- The strength slider uses a 25 ms single-shot timer and blends the cached original/smoothed preview through the cached soft mask. It does not rerun face detection or bilateral filtering while the slider moves.
- The same masked blend function is used for preview, batch, and full-resolution export so the strength setting remains consistent.
- The image viewport caches its scaled QPixmap. Mouse panning only changes the draw offset and blits the cached bitmap; wheel zoom and viewport resize regenerate the scaled bitmap.
- Selecting an item in the batch queue loads that photo into the editor; adding a new batch selection automatically opens its first newly added photo.



## Previous Retouch Studio mask architecture (reference)

The `stmastering/2` branch `work/stable-0.8.0` uses a materially better semantic-mask pipeline than the current AP oval mask:

- SCRFD supplies face boxes and five keypoints; MediaPipe Face Mesh landmarks provide precise eye, brow and lip exclusions.
- BiSeNet ResNet-18 face parsing produces 19 semantic classes; the old adapter selects the upstream skin classes and maps the face crop back into the full image.
- A separate YCbCr skin candidate mask and adaptive CIE Lab colour gate distinguish usable skin from hair, background and accessories. The pipeline keeps soft-skin, raw-candidate, clean-donor and exclusion masks separately.
- If protected mode cannot establish a valid face/skin mask, the old pipeline deliberately performs no retouch instead of falling back to a frame-wide skin-colour mask.
- This is the architecture worth porting into AP. The supplied `models_bundled.zip` does not provide the same BiSeNet semantic parser weights; BlazeFace and `contours.tfl` are not substitutes.
- The old source comments mark both SCRFD and BiSeNet weights as non-commercial research use. Their model licences and exact weight provenance must be cleared before bundling or distributing them. Do not copy those weights into AP on the assumption that the source code licence also covers model weights.

## Windows package size strategy

- Use PySide6 Essentials, not the full PySide6 meta-package; Qt WebEngine and PDF add-ons are not needed by this editor.
- Use MediaPipe's OpenCV contrib dependency; prune the unused FFmpeg video-I/O binary because Qt renders the UI.
- Avoid collecting every module/data file from OpenCV and MediaPipe. Collect runtime binaries and MediaPipe Tasks modules only.
- Exclude unused Matplotlib and tkinter from the frozen executable.
- Bundle only the two active, pinned MediaPipe runtime models. Duplicate/unused BlazeFace, FSSD and contour models are omitted. Unverified archive weights are not loaded or packaged.
- ZIP compression is applied after PyInstaller onedir packaging. A future installer can use LZMA/solid compression, but extraction time and antivirus false positives should be measured before changing format.


## Compute backend policy
- The default backend is automatic: use OpenCV CUDA only when the installed OpenCV build exposes a working CUDA device and bilateral-filter API; otherwise use CPU.
- Both tiled bilateral retouch and proxy resizing use the backend abstraction, with CPU fallback if a CUDA call fails.
- Users can force CPU or request GPU with a safe CPU fallback. Unsupported GPU operations never prevent export.
- OpenCV's standard PyPI wheel is not a CUDA build. CUDA acceleration requires a separately built and packaged OpenCV distribution with matching CUDA runtime and driver.
- Face Landmarker and LiteRT inference use their own runtime/device capabilities; the image-processing backend does not falsely imply that neural inference has moved to GPU.
- Full-resolution skin retouch uses a fused tiled filter/blend path to reduce peak temporary memory. The original, final output and face mask still occupy memory; disk-backed streaming codecs remain a future optimization.
