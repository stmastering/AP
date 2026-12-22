# ADR 0001: Native UI with egui and wgpu

- Status: Accepted
- Date: 2026-12-20

## Context
HumanPro is a Windows photo editor with an interactive image viewport, overlays, masks, and dense controls. The rewrite targets Rust across the complete application.

## Decision
Adopt egui through eframe and use its wgpu renderer. Keep composition in humanpro-app and view code in humanpro-ui. UI communicates through explicit commands/results and contains no image algorithms.

## Consequences
- Native Rust UI avoids a separate web frontend.
- egui supports custom viewport interaction and GPU-backed display.
- UI tests need screenshot/manual acceptance alongside logic tests.
- GPU failure needs a graceful fallback or clear diagnostic.
- Decoding, inference, and full-resolution work must not block UI.
  
## Alternatives
Slint remains viable, but egui is the preferred initial fit for a custom image canvas. Electron/web UI is rejected to avoid a second application stack.
