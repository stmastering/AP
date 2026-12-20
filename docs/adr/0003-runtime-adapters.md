# ADR 0003: Isolate native and ML runtimes behind adapters

- Status: Accepted
- Date: 2026-12-20

## Decision
MediaPipe, ONNX Runtime, LiteRT, and LibRaw are integration details behind crate-local adapter traits. Runtime handles, tensor structures, C pointers, and runtime error types never cross into core or UI.

## Consequences
- Runtime versions can change independently.
- Windows packaging and ABI compatibility are isolated and testable.
- Each adapter needs explicit preprocessing/postprocessing contracts.
- CPU/GPU provider selection is capability-based and observable.
- Third-party licensing and redistribution obligations must be verified before bundling.
