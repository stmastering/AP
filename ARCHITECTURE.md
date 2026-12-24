# AP editor integration architecture

## Chosen direction

**RapidRAW is the editor and RAW-engine base; AP is the portrait-AI specialization.**

- `vendor/rapidraw` is the pinned upstream RapidRAW source. Use it for the production Tauri application, RAW development, image library, preview workers, GPU rendering, caches, history, and export.
- Keep AP's portrait algorithms and models as a separate extension. Do not replace them with similarly named RapidRAW features.
- Keep the AP Rust crates as the portable implementation and test surface for the portrait pipeline.
- Keep `src/humanpro/` as the behavioral reference until Rust output and UI behavior have parity.
- Keep `models/manifest.yaml` as the source of truth for model URLs, versions, and SHA-256 hashes. Model binaries are staged by CI and are not committed to the repository.
- Keep the current AP shell available as a validation harness during migration; it is not the target shipping editor.

## Integration constraints

1. Preserve the AP MediaPipe 478-point face analysis, BiSeNet skin/neck/ear mask, protected eyes/brows/lips, and ABPN smoothing/blemish pipeline.
2. Preserve AP's own mask visualization, retouch strength, face white balance, batch progress, and export behavior. Reuse RapidRAW's workspace and job infrastructure rather than creating a second editor shell.
3. Do not pass full-resolution pixel buffers through JSON IPC. Use native image state, job IDs, bounded preview assets, and Tauri events/channels.
4. Run decode, mask generation, inference, and export off the UI thread. Cancel stale work when the selected image changes.
5. Use RapidRAW's RAW and render pipeline. Do not introduce an embedded-JPEG first-frame shortcut in the full editor.
6. Keep RapidRAW's native AI tools independent from AP portrait retouch. Similar feature names do not imply algorithmic equivalence.
7. Preserve upstream AGPL-3.0 attribution and third-party model/runtime licenses.

## Compatibility notes

| Area | AP | RapidRAW | Integration decision |
|---|---|---|---|
| Tauri | 2.13 | 2.13 | Same major/minor API line |
| RAW decoder | Rawler commit `70760326` | Same Rawler commit | Reuse RapidRAW's decode pipeline |
| Rust | workspace MSRV 1.89 | MSRV 1.100 | Build the host with current stable Rust |
| WGPU | 27 | 31 | Use RapidRAW's GPU renderer; do not link AP's GPU crate into the host yet |
| ONNX Runtime | ort rc.15 / API 22; runtime 1.24.4 | ort rc.15 / API 22; runtime 1.24.4 | Share one verified runtime DLL and initialize it once; do not load parallel incompatible ONNX Runtime versions |
| LiteRT / MediaPipe | AP-specific native runtimes | Not the AP runtime stack | Stage AP DLLs and models as a separate resource bundle |

AP and RapidRAW now target the same ONNX Runtime ABI and runtime version. The Windows package must contain one verified `onnxruntime.dll`, shared by both engines; loading two different DLL versions with the same module name in one process is not a safe isolation strategy.

## Migration phases

1. Build the pinned RapidRAW submodule as a standalone Windows application and keep that build in CI.
2. <badge>Complete</badge> Restore AP portrait-mask behavior in `humanpro-ai`, with tests for semantic exclusions and landmark-protected regions.
3. Integrate the AP pipeline as a native RapidRAW extension, using RapidRAW's loaded image and background-job lifecycle.
4. Port the AP portrait controls and mask overlay into the RapidRAW React workspace.
5. Verify RAW decode → preview → edits → AP mask/retouch → full-resolution export on Windows.
6. Package the RapidRAW-based AP application with checksum-verified models, one shared ONNX Runtime DLL, and AP-specific MediaPipe/LiteRT runtimes.
