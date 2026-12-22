# Audit of supplied model archives

This note records what was found in the supplied `models_bundled.zip` and `Fac.rar` files. It does not certify the provenance or redistribution rights of those files.

## `models_bundled.zip`

| File | Observable role / metadata | Decision |
|---|---|---|
| `blazeface.tfl` | Face detector; model strings identify a BlazeFace front detector | Not loaded; Face Landmarker already bundles face detection |
| `contours.tfl` | Face-contour model; strings identify FaceMesh/contours | Not loaded; dense landmarks come from Face Landmarker |
| `fssd_25_*` and `fssd_medium_*` | Face detector variants with anchor files | Not loaded; duplicate detection stage |
| `selfiesegmentation_mlkit-...tflite` | Selfie/person segmentation candidate, 256×256 | Not loaded; current pinned Google LiteRT model has a verified source and hash |
| `retouch.tflite` | Embedded names include `image` and `inpainted_image`; appears to be an inpainting model | Quarantined; not treated as skin retouch without model card, tensor contract and license |
| `gender.tflite` | Classifier-like model; exact task not verified | Quarantined |
| `BCLjoy_200.emd`, `BCLlefteyeclosed_200.emd`, `BCLrighteyeclosed_200.emd` | Labels suggest expression/eye-state classifiers | Quarantined |
| `LMprec_600.emd` | Model descriptor/weights; exact task not verified | Quarantined |
| `MFT_fssd_*.pb` and anchor files | FSSD model metadata and anchors | Not loaded; duplicate detector assets |

The archive does not contain a verified semantic face-parsing model that labels skin, hair, eyebrows, eyes, lips and other facial regions separately. It therefore cannot replace the missing skin parser.

## `Fac.rar`

The archive contains Android `.so` native libraries, including face-detector and TensorFlow Lite JNI/GPU libraries. These are Android ELF binaries, not Windows DLLs. They are not added to the Windows application.

## Active, supported runtime

The Windows application uses only these pinned Google model assets:

- `face_landmarker.task` — face detection and 478 landmarks, loaded through MediaPipe Tasks.
- `selfie_segmenter.tflite` — person segmentation, loaded through LiteRT.

Their source URLs and SHA-256 values are recorded in `models/manifest.yaml`. The person segmenter is optional for face retouch and required for Body Reshape.

## FaceApp comparison

FaceApp's internal production pipeline is proprietary and not fully documented publicly, so this project does not claim to reproduce it. The safe architectural comparison is at the feature-pipeline level: face detection → dense landmarks → semantic region/skin mask → retouch/restoration → controlled blend. HumanPro currently has the first two stages and a geometric face-region mask; semantic skin parsing and neural texture restoration remain future work.
