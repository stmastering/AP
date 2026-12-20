# Portrait AI compatibility contract

Python remains the executable reference. The current pipeline is MediaPipe Face Landmarker, BiSeNet semantic parsing and ABPN retouch, not generic skin blur.

## Face detection
- 478 landmarks per accepted face; maximum 50 unique faces.
- Full-frame inference and 2x enlarged recovery for small faces.
- Overlapping 768px tiles with 25% overlap.
- Map tile detections back to original normalized coordinates before de-duplication.
- Greedy largest-face-first de-duplication with IoU >= 0.35.
- Segmentation crop: max(1.42x face width, 1.58x face height), shifted down 16% of face height.

## Skin mask
- BiSeNet input: RGB 512x512 float32 with ImageNet mean/std normalization.
- Output: 19 classes; resize label map with nearest-neighbor.
- Skin/nose/neck classes 1, 10, 14. Outer ears 7, 8 at 0.28 alpha.
- Protected classes: 2, 3, 4, 5, 6, 9, 11, 12, 13.
- Also protect landmark-derived eye, brow and lip polygons; dilate guards before feathering and zero protected pixels after feathering.

## ABPN retouch
- Smoothing input/output: [1,512,512,3]; blemish input/output: [1,768,768,3] and [1,768,768,1].
- Per-face square crop: 1.55x face width / 1.72x height, shifted down 12% of face height.
- Preserve nonlinear smoothing-output transform.
- Blemish threshold 0.35; soft transition 0.35-0.50; Telea inpainting radius 3.
- Final compositing uses soft face mask, Gaussian feather sigma 1.2 and normalized strength.

## Current Rust coverage
- Face geometry, source-coordinate tile mapping, greedy IoU de-duplication and both legacy crop geometries are represented as deterministic helpers.
- BiSeNet class selection, ear alpha, guard dilation and feathering are represented as deterministic mask routines.
- Landmark contour rasterization is available for eye/brow/lip protection.
- Native MediaPipe and ONNX Runtime adapters are now present behind opt-in Cargo features.
- LiteRT ABPN adapter, full tile scheduler and end-to-end golden tests remain required before AI parity is claimed.
