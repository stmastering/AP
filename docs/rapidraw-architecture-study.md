# RapidRAW architecture study and AP adaptation plan

**Research date:** 2026-12-23  
**Reference project:** [CyberTimon/RapidRAW](https://github.com/CyberTimon/RapidRAW)  
**AP baseline:** `feature/rust-rewrite-foundation` at `52c9b921fc80072e6138bc5d309a7659353ba39e`

This document records an architecture study, not a code import. AP remains an independent local-first portrait editor. The goal is to adopt proven engineering patterns where they fit AP's product and current Rust workspace.

## 1. License and reuse boundary

RapidRAW is published under **GNU Affero General Public License v3.0 (AGPL-3.0)**. Non-commercial intent does not waive the license. Private study and private execution are distinct from conveying a modified or derivative program to others. If AP incorporates RapidRAW code or a derivative of it and distributes that program, AGPL obligations may apply to the covered work, including source availability and the required notices. Network use of a modified AGPL program can also trigger source-offer obligations.

AP's Rust workspace currently declares `license = "UNLICENSED"`. Therefore:

- Do not copy RapidRAW source files, substantial code fragments, shaders, UI assets, or other copyrightable implementation into AP by default.
- Do not add RapidRAW as a submodule or build dependency as a shortcut to implementation.
- Reimplement required behavior independently against AP's existing interfaces and architecture.
- Review each model's weight license separately from the source-code license. A model hosted by the RapidRAW author is not automatically AGPL-licensed or cleared for redistribution.
- Review transitive dependencies and bundled native runtimes independently; the application's non-commercial status is not a substitute for license compliance.
- If direct code reuse is later considered necessary, stop and obtain an explicit project-level licensing decision before integrating it.

This is an engineering compliance boundary, not a legal opinion.

## 2. Relevant RapidRAW design patterns

The following observations are based on the public Rust source tree, especially `decode/`, `render/`, `ai/`, `export/`, and `app/`.

### 2.1 Separate decode, develop, render, and export

RapidRAW keeps RAW decoding and metadata handling separate from the develop stage and from export encoding. Its RAW path handles camera metadata, orientation, embedded previews, white balance, demosaicing, highlight recovery, and camera matching before handing pixels to later processing.

**AP adaptation**

- Keep `humanpro-raw` responsible for decoder integration and RAW metadata, not UI concerns.
- Keep `humanpro-imaging` responsible for pixel-domain operations, color transforms, LUTs, and image I/O.
- Keep `humanpro-core` responsible for versioned, non-destructive edit recipes and document state.
- Keep `humanpro-ai` responsible for inference and AI-derived masks/results.
- Keep `humanpro-app` / `humanpro-ui` as orchestration and presentation layers.
- Do not collapse RAW decode, portrait retouch, color grading, and file encoding into one large processing function.

### 2.2 Preview and final-resolution paths must be distinct

RapidRAW has explicit fast RAW development and full-quality development paths. Its processing stages can use different decode quality while retaining the source for final work.

**AP adaptation**

- Decode the source once where practical and retain an immutable source/document representation.
- Use bounded display proxies for interactive preview.
- Store edits as parameters, not destructive pixel mutations.
- Re-run the same semantic operation and parameter set against original-resolution pixels during export.
- Ensure preview and export share the same operation definitions and color-space conventions; only resolution and quality policy should differ.

This matches AP's existing non-destructive pipeline ADR and high-resolution design notes. It should be treated as an invariant, not an optional optimization.

### 2.3 GPU compute should be an optional backend, not a correctness dependency

RapidRAW's develop path has a WGSL/wgpu compute implementation and a CPU fallback. GPU pipelines are initialized and cached against the owning device; device changes invalidate the cached pipeline state.

**AP adaptation**

- Preserve CPU as the deterministic baseline and fallback.
- Add GPU acceleration only behind a narrow backend interface with explicit capability detection.
- Never assume that the presence of a GPU means a supported compute API or a usable neural-inference delegate.
- Keep CPU/GPU output parity tests for operations where small numeric differences are acceptable; define tolerances explicitly.
- Treat device loss, allocation failure, and unsupported formats as recoverable backend-selection events, not reasons to lose the edit or crash the app.

AP already has a CPU-first strategy and optional OpenCV CUDA support documented. A future wgpu backend should be evaluated against the current Rust imaging crate before adding a second GPU abstraction.

### 2.4 Memory budgeting and tiled processing

RapidRAW includes a shared memory budget/reservation abstraction and tiled AI inference with overlap, mirrored boundary sampling, and weighted blending. These techniques prevent full-frame intermediate allocations and reduce visible seams.

**AP adaptation**

- Retain AP's current sequential batch policy: one source/output pair at a time.
- For large portrait images, process expensive full-resolution operations in bounded tiles with a context halo.
- Use overlap and smooth blending where the algorithm needs neighborhood context.
- Make tile size and concurrency depend on a memory budget, not only CPU core count.
- Account for source pixels, destination pixels, model tensors, masks, codec buffers, and GPU staging buffers when estimating peak memory.
- Keep cancellation checkpoints between tiles and ensure cancellation never leaves a partially written final output at the requested destination.

AP's architecture document already specifies 1024 px retouch tiles and a 24–45 MP target. The next step is to validate this against measured peak memory and seam-quality tests rather than importing RapidRAW's constants.

### 2.5 Long-running work belongs in cancellable jobs

RapidRAW separates AI jobs and export tasks from UI commands, reports progress, and uses cancellation tokens/checkpoints.

**AP adaptation**

- UI callbacks should submit typed jobs and receive job IDs/progress/results.
- Workers should own decode/inference/export resources; the UI should not block on them.
- Use generation IDs to prevent stale preview results from replacing a newly selected document.
- Make cancellation cooperative at safe checkpoints.
- Distinguish cancellation, recoverable backend failure, invalid input, and fatal corruption in error types.
- Batch execution should remain bounded and sequential until memory measurements justify controlled parallelism.

## 3. Model and runtime policy

RapidRAW's model registry demonstrates useful operational practices: pinned model revisions, explicit filenames, SHA-256 verification, runtime-specific sessions, and cached model-derived state.

AP already has a model asset registry in `humanpro-models` with pinned hashes, size limits, signatures, and local discovery. Preserve that implementation rather than adopting RapidRAW's registry wholesale.

Before adding any new model to AP, record:

1. Exact upstream repository and immutable revision.
2. Model card and intended task.
3. Code license and weight license as separate entries.
4. Training data/provenance where disclosed.
5. Tensor names, shapes, layouts, data types, normalization, and output semantics.
6. Runtime and platform support, including CPU fallback.
7. SHA-256, file size, and redistribution status.
8. Quality and performance results on a fixed, consented portrait test set.

Do not download or bundle a weight file solely because it is linked from RapidRAW's model registry. The model's own license and redistribution terms must be verified first.

## 4. AP implementation priorities

| Priority | AP area | Work to do | Acceptance evidence |
|---|---|---|---|
| P0 | Build/release | Keep Rust workspace checks, tests, Clippy, and Windows package smoke test green | CI run and launch test |
| P1 | Document pipeline | Formalize immutable source + edit recipe + preview/export parity | Unit tests and golden-image tests |
| P1 | RAW | Keep decoder adapter isolated; preserve metadata/orientation and explicit decode quality | Camera fixture tests by format/body |
| P1 | AI jobs | Typed cancellable jobs with progress and stale-result protection | Cancellation and race-condition tests |
| P2 | Memory | Measure peak RAM and add bounded reservations where concurrent work exists | 24/45 MP stress tests |
| P2 | Tiling | Validate tile overlap/halo and seam-free compositing for AI retouch | Tile-boundary image tests |
| P3 | GPU | Evaluate wgpu only after CPU baseline and parity tests are stable | Capability matrix and CPU/GPU parity |

## 5. Immediate engineering decisions

1. Keep the existing Rust workspace as the target architecture; do not reintroduce a Python/PySide runtime into the Rust release path.
2. Do not copy RapidRAW's Tauri/React stack. AP's Rust-native UI and current workspace are the active direction.
3. Reuse architectural ideas—separation of stages, bounded memory, tiling, cancellation, and explicit runtime capabilities—through independent AP implementations.
4. Treat the current model registry and AP's non-destructive recipe as the source of truth.
5. Fix and verify release packaging independently from image-processing work. A successful compile is not sufficient; the packaged executable must launch from its final bundle directory.

## 6. Source map reviewed

- `src-tauri/src/decode/raw_processing.rs` — RAW metadata, embedded previews, decode preparation.
- `src-tauri/src/decode/develop.rs` — develop-stage CPU/GPU compute structure.
- `src-tauri/src/decode/image_loader.rs` — decode orchestration and preparation stages.
- `src-tauri/src/app/memory_budget.rs` — memory reservation and back-pressure.
- `src-tauri/src/ai/tiling.rs` — overlapped tile extraction and blending.
- `src-tauri/src/ai/jobs.rs` — background AI job orchestration.
- `src-tauri/src/export/tasks.rs` — asynchronous export task/cancellation path.
- `src-tauri/src/ai/models.rs` — model assets, hashes, and runtime session management.

No RapidRAW source code or model weights are included by this document.
