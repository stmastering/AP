# HumanPro desktop architecture

## Target architecture

- **React + TypeScript + Vite**: editor workspace, library, panels, tools, overlays, shortcuts, and UI state.
- **Tauri 2**: desktop window, native file dialogs, event transport, and a narrow, typed IPC boundary.
- **Rust application bridge** (`humanpro-desktop`): Tauri commands, asynchronous job orchestration, preview transport, and application lifecycle.
- **Existing Rust domain crates**: `humanpro-core`, `humanpro-imaging`, `humanpro-raw`, `humanpro-gpu`, `humanpro-ai`, `humanpro-models`, and `humanpro-storage`.

## Migration constraints

1. Preserve the existing non-destructive `EditState` / `Recipe` data model.
2. Keep decoding, rendering, RAW development, AI inference, masks, and export in Rust.
3. Do not send full-resolution pixel buffers through JSON IPC. Send job IDs and metadata; deliver previews through bounded image assets or binary channels.
4. Keep expensive decode, preview, AI, and export work off the UI thread. Report progress through Tauri events.
5. Keep egui implementation available during migration, but remove it from the production launch path.
6. Port RapidRAW UI components and interactions under AGPL-3.0 with upstream attribution. Replace RapidRAW-specific backend commands with HumanPro IPC commands.
7. Do not remove legacy Python modules until no active UI or scripts import them.

## Phases

- Phase 1: Tauri desktop shell, React build, native image-open bridge, and CI validation.
- Phase 2: port RapidRAW library/editor workspace, reusable controls, curves, masks, and dialogs.
- Phase 3: typed IPC for recipes, preview rendering, GPU color pipeline, history, presets, and export.
- Phase 4: HumanPro AI retouch, skin masks, texture restoration, model/runtime management, and progress events.
- Phase 5: remove egui from the shipping executable and retire obsolete UI paths after parity tests.
