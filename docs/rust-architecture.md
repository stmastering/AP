# HumanPro Rust architecture

Status: proposed foundation, 2026-12-20. Scope: full application rewrite. Python remains the behavioral reference during migration.

## Goals

- Replace Python/PySide6 with a native Rust desktop application.
- Preserve behavior, model assets, presets, and supported workflows.
- Keep image processing local; no image-upload service is introduced.
- Keep the editing core independent from UI and concrete inference runtimes.
- Require parity tests before replacing a legacy processing path.

## Workspace boundaries

| Crate | Responsibility | Boundary |
|---|---|---|
| humanpro-core | Documents, edit state, recipes, history | No UI, codecs, or runtimes |
| humanpro-imaging | Pixel buffers, color and image algorithms | No UI |
| humanpro-ai | Model contracts and inference orchestration | Runtime adapters hidden |
| humanpro-raw | RAW decoding adapter | No UI or application state |
| humanpro-batch | Batch job domain and scheduling | No UI |
| humanpro-storage | Recipes, preferences, cache metadata | No UI |
| humanpro-ui | egui views and interaction | No concrete codec/runtime internals |
| humanpro-app | Composition root and executable | Wires adapters together |

Dependencies point inward toward core contracts.

## UI decision

Use egui via eframe with the wgpu renderer. The first release target is Windows x64. UI renders view state and dispatches commands; it does not own pixel algorithms. Decoding, inference, and full-resolution rendering must run off the UI thread. Renderer/device failure must produce an actionable diagnostic.

## Document and rendering model

An open document references its source and immutable source metadata. Edits are represented as serializable, non-destructive recipe state. Source pixels are never mutated. Preview and export share ordered operation definitions.

Before color-critical algorithms land, pixel buffers must explicitly describe dimensions, channel layout, color space, transfer function, alpha semantics, and orientation. The intended pipeline is decode (or RAW adapter), orient and color-manage, generate bounded preview, apply edits and masks, render full resolution, then atomically write output under an explicit metadata policy.

Tiled rendering and cache eviction are required for large images. Cache keys include source identity, edit revision, render scale, and algorithm/model versions.

## AI/runtime boundary

Face landmarks, semantic parsing, and retouch inference are separate capabilities. MediaPipe, ONNX Runtime, and LiteRT integrations live behind adapter traits. Tensor names, input normalization, resize policy, color order, and output interpretation belong to each model adapter. Model files are not silently replaced or downloaded without a user-facing policy.

The current model manifest identifies at least one model as personal-research/non-commercial. Licensing must be reviewed before commercial distribution.

## RAW boundary

Use LibRaw behind humanpro-raw. No C pointers or LibRaw types escape that crate. Demosaic, white balance, color profile, orientation, and bit-depth behavior must be defined by golden tests against the current rawpy path. Verify build and redistribution licensing for the selected LibRaw packaging.

## Compatibility gates

Treat Python as the executable specification until parity is established. Build golden fixtures for image decode/orientation/metadata; LUT parsing and interpolation; tone and white-balance math including tint; face detection and de-duplication; skin/protected-region masks; ABPN preprocessing, tensor shape, and compositing; RAW settings; recipe/preset round trips; and export behavior.

For each feature record input fixture, legacy output, Rust output, tolerances, and platform variance. Do not remove Python code or tests until the replacement passes the relevant acceptance suite.

## Not included in foundation

No production codec, RAW decoder, inference runtime, LUT engine, retouch algorithm, or full editor UI is implemented yet. These require explicit compatibility decisions and dedicated tests.
