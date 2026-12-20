# Portrait AI compatibility contract

Python is the reference implementation. The current pipeline is not a generic skin blur: MediaPipe Face Landmarker locates faces, BiSeNet parses face regions, and ABPN produces smoothing and blemish maps.

## Face detection
- 478 landmarks per accepted face; maximum 50 unique faces.
- Full-frame inference plus a 2x enlarged pass for small group-photo faces.
- Overlapping 768px tiles; 25% overlap in the Python implementation.
- Tile detections map to source coordinates before de-duplication.
- Greedy largest-face-first de-duplication uses IoU >= 0.35.

## Skin mask
- BiSeNet input: RGB, 512x512, float32, ImageNet mean/std normalization.
- Output: 19 semantic classes; argmax label map is resized with nearest-neighbor.
- Skin/nose/neck: classes 1, 10, 14. Outer ears: classes 7, 8 at 0.28 alpha.
- Protected classes: 2, 3, 4, 5, 6, 9, 11, 12, 13.
- Landmark-derived eye, brow and lip polygons are dilated before removal from the feathered mask.
- Face crop uses 1.42x landmark width / 1.58x height, shifted down by 16% of face height.

## ABPN retouch
- Smoothing input/output: [1, 512, 512, 3], float32 input.
- Blemish input/output: [1, 768, 768, 3] and [1, 768, 768, 1].
- Per-face square crop: 1.55x face width / 1.72x height, shifted down by 12% of face height.
- Smoothing model output uses the legacy nonlinear blend transform.
- Blemish probability threshold: 0.35; soft transition 0.35-0.50; Telea inpainting radius 3.
- Final compositing uses face mask, Gaussian feather sigma 1.2 and normalized strength.

## Implementation note
The initial Rust mask routines are deterministic building blocks, not yet a full FaceMasker port. Landmark polygon protection and the exact tile scheduling must be implemented and regression-tested before declaring AI parity.
