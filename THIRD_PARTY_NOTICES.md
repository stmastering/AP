# Third-party notices

AP is configured here as a personal research build. The license of the application code does not override the license of a model checkpoint or its training dataset. This notice records the status supplied with the research specification; entries marked unverified are not represented as cleared.

## Models bundled in the Windows build

### MediaPipe Face Landmarker
- File: `face_landmarker.task`
- Source: https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
- SHA-256: `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff`
- License: Apache-2.0
- Use: face detection and dense facial landmarks.

### BiSeNet Face Parsing — ResNet18 v2 ONNX
- File: `resnet18_v2.onnx`
- Source: https://github.com/yakhyo/face-parsing/releases/download/weights/resnet18_v2.onnx
- SHA-256: `e2be78c67f667d59d2ab4a21071b00954824c4c3b329dd92593afd319dd70a16`
- Code license: MIT (yakhyo/face-parsing).
- Weight terms: non-commercial research only; trained on CelebAMask-HQ, whose dataset terms are non-commercial.
- Use: semantic face parsing; AP combines skin (1), nose (10), neck (14) and softly weighted outer ears (7, 8), while protecting brows, eyes, lips and mouth.
- Runtime: ONNX Runtime CPU (MIT; Microsoft); its license text is included in `LICENSES/ONNX-Runtime-MIT.txt`. The BiSeNet repository MIT license is included in `LICENSES/BiSeNet-MIT.txt`.
- The checkpoint remains non-commercial research-only regardless of the permissive code license; do not use this build commercially.

## Research-only models not bundled

| Model | Code license | Weight / dataset terms in supplied specification | Status |
|---|---|---|---|
| CodeFormer | S-Lab-1.0 | non-commercial | Not bundled: source URL, exact checkpoint and SHA-256 not pinned; license not independently verified. |
| GFPGAN v1.4 | Apache-2.0 | non-commercial (StyleGAN2-NC + FFHQ) | Not bundled: source URL, exact checkpoint and SHA-256 not pinned; license not independently verified. |
| Real-ESRGAN x2 | BSD-3-Clause | unknown | Blocked until checkpoint terms are verified. |
| InsightFace ArcFace | MIT | non-commercial (model zoo) | Not bundled: exact model, source URL and SHA-256 not pinned. |

The remaining unbundled entries have not been independently cleared; the table above is a research inventory, not a legal clearance. Personal/non-commercial use does not turn an unknown license into a permission.

### User-supplied Google ML Kit Face Detector V2 model assets (not bundled)
The supplied archive contains a coordinated ML Kit face-detector asset set, not a self-contained Python face-recognition module:
- blazeface.tfl — detector network (input [1, 224, 128, 3], outputs [1, 564, 16] and [1, 564, 1]).
- contours.tfl — contour/landmark network (input [1, 192, 192, 3], outputs [1, 1, 1, 266] and [1, 1, 1, 1]).
- fssd_25_8bit_*.tflite and fssd_medium_8bit_*.tflite — alternate quantized detector networks, paired with fssd_anchors_v2.pb or fssd_anchors_v5.pb.
- LMprec_600.emd, BCLjoy_200.emd, BCLlefteyeclosed_200.emd, BCLrighteyeclosed_200.emd and MFT_fssd_*.pb are associated auxiliary assets in the same archive.

The supplied tensor shapes were inspected from the FlatBuffer metadata; this does not establish image preprocessing, output decoding, anchor generation, landmark coordinate semantics, or detection quality. Public ML Kit runtime logs show these model files being loaded by libface_detector_v2_jni.so; the archive does not contain that native engine. Therefore the assets cannot be activated by simply copying them into AP or passing them to the existing LiteRT segmentation wrapper.

License/redistribution terms for these exact model weights and auxiliary files are not verified. They remain research-only and are not included in the Windows installer. AP continues to use the independently pinned Apache-2.0 MediaPipe Face Landmarker for face detection and landmarks.

### Alibaba DAMO ABPN skin retouching (LiteRT conversion)

- Upstream architecture: ABPN, “Adaptive Blend Pyramid Network for Real-Time Local Retouching of Ultra High-Resolution Photo”, CVPR 2022.
- Original project: https://modelscope.cn/models/damo/cv_unet_skin_retouching_torch/summary
- Published LiteRT conversion: https://huggingface.co/ellyxeo/skin-retouch-gpu
- License: Apache-2.0; the conversion repository includes its license. Original pretrained weights are attributed to Alibaba DAMO Academy.
- `skin-smooth-512-gpu.tflite` SHA-256: `c50b14b594f5136bccbf35ff11ea20c075f681ad4d088ecbc24466cdab52b043`.
- `skin-blemish-768-gpu.tflite` SHA-256: `8dce541ec9c75fec40e85433832b4c781b9b7d7f23dfcbc93635bd222fdccfc5`.
- The published conversion contains the blend-layer generator and blemish detector, but not the original inpainting network or a skin segmentation graph.
- AP retains its existing MediaPipe landmarks and BiSeNet skin mask. Detected blemishes are filled using OpenCV Telea inpainting; this fill stage is classical image processing, not a neural inpainting model.
- Runtime: LiteRT CPU interpreter. GPU delegate execution on Windows/AMD hardware is not claimed or assumed.

## Runtime libraries
- MediaPipe: https://github.com/google-ai-edge/mediapipe — Apache-2.0.
- LiteRT: https://github.com/google-ai-edge/LiteRT — Apache-2.0.
- OpenCV: https://github.com/opencv/opencv — Apache-2.0.
- Pillow: https://github.com/python-pillow/Pillow — HPND.
- PySide6 Essentials: https://www.qt.io/licensing/ — LGPLv3/GPLv3/commercial terms; this build must ship the corresponding Qt notices and comply with the applicable LGPL obligations.


## RAW decoding
- `rawpy`: https://github.com/letmaik/rawpy — MIT; license text is included as `LICENSES/rawpy-MIT.txt`.
- `rawler`: https://github.com/dnglab/dnglab/tree/main/rawler — LGPL-2.1-only; the dependency is pinned to dnglab commit `70760326b5a4b1bebbf1b65267481462f1a03a32`, matching the decoder revision used by the pinned RapidRAW source.
- `rawler` is used for sensor decoding and its linear develop pipeline, including its Bayer RCD and X-Trans Markesteijn demosaic implementations where supported, black/white scaling, DNG opcodes, active-area crop and camera white balance.
- RapidRAW layers its own custom tiled CPU/GPU demosaic, camera-to-working-space matrix, highlight recovery and hot-pixel processing on top of rawler. Those RapidRAW-specific stages are not yet fully ported; matching the decoder crate and revision alone does not guarantee pixel-identical output.


## RapidRAW user interface and GPU develop engine

HumanPro's native editor workspace and GPU develop backend are adapted from the user-interface design, interaction patterns, and GPU compute architecture of [RapidRAW](https://github.com/CyberTimon/RapidRAW), Copyright © CyberTimon and contributors.

- Upstream project: https://github.com/CyberTimon/RapidRAW
- Upstream license: GNU Affero General Public License, version 3 (AGPL-3.0)
- UI adaptation date: 2026-12-23. RapidRAW's React/TypeScript panels and workflows are being ported to HumanPro's native Rust/egui application; the port is modified and is not a drop-in copy of the React frontend.
- The HumanPro GPU develop implementation is modified for HumanPro's Rust workspace, RGB image buffers, and non-destructive edit recipes.
- Modified portions are distributed under AGPL-3.0-only. The complete license is provided in the repository-root LICENSE file.

HumanPro's WGPU develop backend is adapted from the GPU compute architecture and color-development behavior of [RapidRAW](https://github.com/CyberTimon/RapidRAW), Copyright © CyberTimon and contributors.

- Upstream project: https://github.com/CyberTimon/RapidRAW
- Upstream license: GNU Affero General Public License, version 3 (AGPL-3.0)
- The HumanPro GPU develop implementation is modified for HumanPro's Rust workspace, RGB image buffers, and non-destructive edit recipes.
- Modified portions are distributed under AGPL-3.0-only. The complete license is provided in the repository-root LICENSE file.


## RapidRAW frontend source

The RapidRAW repository is pinned as a source submodule at `vendor/rapidraw`, commit `c592f66cfd3dd1416a8d3cfbcf6dab134fe90003`, for the React/TypeScript interface migration.

- Upstream: https://github.com/CyberTimon/RapidRAW
- Copyright: CyberTimon and contributors.
- License: AGPL-3.0.
- HumanPro adapts the upstream interface to its own Rust commands and image-processing pipeline. RapidRAW's application backend is not substituted for HumanPro's backend.
