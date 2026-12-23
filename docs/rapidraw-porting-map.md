# RapidRAW integration and porting map

## Upstream baseline

- Upstream: https://github.com/CyberTimon/RapidRAW
- Baseline commit: `1ffa50dc1d45c9514846c4054d69cab42862db56`
- Baseline date: 2026-12-23
- AP consumes RapidRAW as the `vendor/rapidraw` Git submodule. The submodule is a source reference and provenance anchor; it is not compiled as a second application.

## Integration rule

Reuse upstream algorithms and implementation where their contracts fit. Keep AP's existing React + Tauri shell, recipe/document model, IPC surface, AI portrait workflow and crate boundaries. Do not import RapidRAW's whole Tauri application or replace AP's product UI with the upstream application.

Port at module boundaries, preserving upstream attribution and AGPL-3.0 obligations. Do not silently translate a different algorithm into a similarly named AP feature.

## Capability inventory

| RapidRAW upstream area | AP status | Integration direction |
|---|---|---|
| `decode/white_balance.rs` | Partial: AP has Kelvin/tint recipe fields and Bradford XYZ helper, but no Robertson temperature/tint model or camera-neutral estimation | Port the upstream white-balance model and camera-neutral math into `humanpro-imaging`; adapt to AP's linear Rec.2020 D65 contract and test against upstream reference cases |
| `decode/develop.rs`, `decode/demosaic.rs`, `decode/hot_pixels.rs` | Partial: AP uses the same pinned Rawler revision and obtains linear sRGB, but RapidRAW's custom demosaic, highlight recovery and hot-pixel stages are not fully present | Port only missing Rawler-adjacent stages; keep camera-space metadata and immutable source data available; compare output against upstream fixtures |
| `render/color_space.rs`, `render/agx.rs`, `render/hdr.rs` | Partial: AP has Rec.2020/sRGB matrices, Bradford and OKLab scalar transforms; no complete AgX/HDR output transform | Port color-space primitives and AgX/HDR output transform as named display stages; do not clamp scene-linear intermediates |
| `render/gpu/*` | Partial: AP has a WGPU 27 compute backend; upstream currently uses WGPU 31 and a larger persistent-texture pipeline | Port shader algorithms and resource-lifetime/cache design incrementally; adapt APIs to pinned WGPU 27 before considering a dependency upgrade |
| `render/cache_utils.rs`, `preview_worker.rs`, `source.rs` | Partial: AP has a simple stage cache and Tauri preview path; no complete persistent GPU render graph | Extract typed stage keys, immutable source identity, preview scheduling/cancellation and cache invalidation into AP services |
| `adjustments/*` | Partial: AP recipe covers common develop controls; advanced lens/LUT/geometry tools are incomplete | Map adjustment semantics and ranges before porting each stage; retain AP recipe serialization compatibility |
| `masks/*`, `retouch/*` | AP has separate portrait AI/mask pipeline; not equivalent to RapidRAW's general masks/clone/heal/liquify | Reuse compatible mask geometry and retouch algorithms only after defining a shared mask/document contract |
| `export/*` | Partial: AP has basic image output; full profile-aware/HDR/export task pipeline is not integrated | Port encoder/output-transform ideas after preview and export share the same render graph |
| React editor components | AP has its own React UI, with a different product scope | Port selected interaction patterns/components only when their data contracts map cleanly; do not wholesale replace AP screens |

## Compatibility constraints

- AP workspace currently declares Rust 1.89; upstream currently declares Rust 1.100.
- AP currently pins WGPU 27.0.1; upstream uses WGPU 31.0.1.
- AP's document working buffer is linear-light Rec.2020 D65. Upstream uses a configurable working-space abstraction; conversions must be explicit.
- AP's Tauri app remains the only desktop shell. No second Tauri runtime or duplicate window lifecycle.
- Keep the legacy Python/egui migration references until feature parity and release validation are complete.
- Windows CI is the acceptance gate for each port. A port is not complete based on compilation alone: add numerical/fixture tests and preview/export consistency tests.

## Ordered port plan

1. Pin the current upstream source and preserve provenance.
2. Port the Robertson white-balance model and camera-neutral estimation into the imaging layer.
3. Port the complete color-space and AgX/HDR output-transform path with Rec.2020 D65 boundary tests.
4. Build the persistent GPU texture/render-graph path under AP's WGPU version, using upstream shaders and cache design as references.
5. Port missing RAW develop stages and validate output against upstream on identical RAW fixtures.
6. Extract adjustment, mask, retouch and export services behind AP's recipe/document interfaces.
7. Bring over only the React controls that expose those integrated capabilities.

## Verification status at baseline

The AP workflow for the preceding commit must complete before the next push. Frontend dependency installation, typecheck, frontend build and Rust formatting have passed in that run; LiteRT setup, RAW smoke fixture, Rust tests, Clippy and Windows packaging were still pending when this map was written.
