# ADR 0008: Execute ABPN models with LiteRT and preserve neural retouch stages
- Status: Accepted
- Date: 2026-12-20

## Decision
Use the published LiteRT Rust binding for the two bundled TFLite models. Validate each model's exact float32 tensor shapes before compilation. Run the existing 512x512 smoothing model and 768x768 blemish model; do not replace either with a generic blur or classical-only approach.

The Rust adapter retains the legacy processing order: BGR-to-RGB crop, replicated border padding, INTER_AREA-style input reduction, normalized float32 inference, nonlinear smoothing blend map, cubic reconstruction, blemish probability threshold and soft transition, Telea inpainting, Gaussian soft blending, then face-mask compositing.

## Deployment
LiteRT's Windows x64 runtime is fetched as pinned, SHA-256-verified native binaries by its build integration. The app must package the runtime DLLs alongside the executable and keep model weights local/offline. No model or runtime is downloaded from within the editor.

## Parity gate
The Rust Telea implementation and interpolation must be compared against OpenCV output on fixed blemish fixtures. If visual or numerical differences exceed the agreed tolerance, replace the relevant primitive with a closer OpenCV-compatible implementation before enabling the Rust retouch engine by default.
