# ADR 0009: Verify bundled models offline; never download at editor runtime
- Status: Accepted
- Date: 2026-12-20

## Context
The Python model manager explicitly disables model downloads. It searches the portable bundle and developer model directory, verifies SHA-256 and file signatures, and reports missing or corrupt models.

## Decision
Add humanpro-models as the single source of truth for the four production assets: MediaPipe Face Landmarker, BiSeNet ResNet18 v2, ABPN smoothing and ABPN blemish detection. Resolve from HUMANPRO_MODEL_DIR, executable-relative models/, executable-relative _internal/models/, then the source checkout models/ directory. Validate maximum file size, expected signature where applicable, and pinned SHA-256 before any runtime receives a path.

No network request, automatic cache creation, or model substitution is permitted. The four models remain the exact existing assets. The ONNX Runtime and MediaPipe native runtime libraries are separately packaged application dependencies, not model weights.
