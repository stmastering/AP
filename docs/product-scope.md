# Product scope and feature roadmap

## Reference benchmark: FaceApp public feature descriptions
The public FaceApp product pages describe portrait retouching, skin tone and blemish correction, wrinkle smoothing, makeup, hair color/style/volume, beard styles, facial feature sizing, eye color, light effects, background/effect filters, presets and before/after comparison. Store listings also describe age/gender transformations and style transfer. This is a feature-category benchmark only, not a specification to reproduce its implementation or assets.

## AP scope

| Capability | Target | Planned implementation |
|---|---|---|
| Open/save portrait | MVP | OpenCV + Qt |
| Before/after | MVP | Original buffer + rendered preview |
| Face-aware smoothing baseline | MVP | Face Landmarker geometry mask + OpenCV bilateral filter; eyes, brows and lips excluded |
| Semantic skin parsing and texture restoration | M3/M4 | Requires a verified face-parsing model and a licensed restoration backend; not active yet |
| Face detection | MVP | MediaPipe Face Landmarker bundle includes face detection |
| Face contours/landmarks | MVP | MediaPipe Face Landmarker 478-point mesh |
| Person/background mask | MVP | MediaPipe Selfie Segmenter through LiteRT; separate from face retouch |
| Blemish/wrinkle cleanup | M3 | Mask-aware classical tools, then validated model |
| Face geometry adjustments | M3 | Landmark-guided local warps with limits |
| Eyes/teeth tools | M3 | Region masks and controlled color/contrast operations |
| Presets and recipe JSON | M3 | Versioned non-destructive operation graph |
| Makeup and hair styling | M4 | Requires dedicated permitted models and assets |
| Background replacement, lighting looks | M4 | Segmentation + independent image operations |
| Batch export and upscale/restoration | M4 | Separate backends, individually validated |

## Explicit exclusions
- Face swap, identity transfer or borrowing another person's identity.
- Reuse of FaceApp source code, models, weights, visual assets, names, icons or proprietary implementation.
- Shipping an unverified model or Android native library as a Windows dependency.
- Claims of skin-specific editing until a face/skin mask is actually applied.

## Product principles
- Local-first processing; no image upload by default.
- Original pixels remain available; effects are editable and reversible.
- Every model has a manifest entry and SHA-256.
- Unsupported or unverified features are labelled as such.
