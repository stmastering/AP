# ADR 0005: Preserve the existing portrait AI pipeline
- Status: Accepted
- Date: 2026-12-20

## Decision
The first Rust portrait pipeline must reproduce the existing three-stage design:
1. MediaPipe Face Landmarker with 478 landmarks, up to 50 faces, enlarged full-frame recovery for small faces, overlapping 768px tiles, and IoU-based de-duplication.
2. BiSeNet ResNet18 v2 face parsing (19 classes, 512x512 RGB input, ImageNet normalization). Skin/nose/neck labels 1/10/14 form the primary mask; ear labels 7/8 are retained at 28%; eyes, brows, lips and mouth labels 2/3/4/5/6/9/11/12/13 are protected.
3. ABPN LiteRT smoothing (512x512x3 float32) and blemish probability (768x768x1 float32), with the same crop geometry, model output transforms, Telea inpainting stage, and soft mask compositing as the legacy implementation.

## Compatibility constraints
- Keep the exact existing model assets and SHA-256 manifest entries.
- Preserve BGR/RGB conversion boundaries and tensor layouts explicitly.
- Preserve landmark mapping to original-image coordinates and current IoU threshold 0.35.
- Keep preview and full-resolution export behavior aligned.
- Do not replace BiSeNet with an oval mask or replace ABPN with a generic blur.
- No model downloads at runtime unless the user explicitly enables a model-management policy.

## Validation
Use portrait fixtures with varied skin tones, makeup, glasses, occlusion, facial hair, profile angles and group-photo face sizes. Compare landmark boxes, label maps, masks and retouched crops against Python. Define per-stage tolerances and require visual review before migration acceptance.
