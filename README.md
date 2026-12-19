# AP

AP is a local-first Windows portrait editor. Images are processed on the user's computer; the application does not upload photos.

## Working application features

- Dark photo-editor workspace with a central preview, zoom/pan and before/after comparison.
- Face detection and 478-point facial landmarks through MediaPipe Face Landmarker.
- Face-aware smoothing through an editable soft mask. Eyes, eyebrows and lips are excluded from the smoothing region.
- Alibaba DAMO ABPN skin retouching: learned smoothing at 512×512 plus learned blemish detection at 768×768; results are composited only through the existing AP skin mask.
- Person segmentation through LiteRT, used separately by Body Reshape; it is not a prerequisite for face retouch.
- Body Reshape with a fixed-height frame and left/right width handles.
- Input formats: JPEG, TIFF, and Canon/Nikon RAW (`.CR2`, `.CR3`, `.NEF`, `.NRW`); RAW developme, Fujifilm RAF (embedded camera JPEG preview)nt uses LibRaw via rawpy.
- Batch grid with asynchronous thumbnails (including RAW), file drop from Explorer, internal drag-reordering and sequential export.
- Portrait and landscape thumbnails keep their natural orientation.
- Full-resolution export from the original image, not from the display thumbnail.

## Processing limits

AP uses the Alibaba DAMO ABPN blend-layer generator for skin smoothing and its companion neural blemish detector. Detected blemishes are filled with OpenCV Telea inpainting because the public LiteRT conversion does not include DAMO's original inpainting network. The final result is restricted by the existing AP BiSeNet skin mask; eyes, brows, lips and background are not processed. This is a research integration, not a claim of equivalence to FaceApp.

Body Reshape uses a classical OpenCV deformation field and a person mask. It is not a neural body-shape model. Complex backgrounds may show artifacts after strong deformation.

## ABPN retouch engine

The application downloads two Apache-2.0 LiteRT assets from the published `ellyxeo/skin-retouch-gpu` conversion of Alibaba DAMO ABPN. Their decompressed TFLite bytes are checked against pinned SHA-256 hashes before use:

- `skin-smooth-512-gpu.tflite` — 512×512 RGB blend-layer generator.
- `skin-blemish-768-gpu.tflite` — 768×768 RGB blemish-probability detector.

The two model graphs run through LiteRT. The published package does not include the original inpainting network, so AP uses the neural detector to localize defects and OpenCV Telea as the fill stage. This is not presented as neural inpainting. GPU-delegate support is not assumed; unsupported systems use the LiteRT CPU interpreter.

## Runtime models

The Windows package includes three pinned runtime model families:

- `face_landmarker.task` — face detection and 478 facial landmarks.
- `selfie_segmenter.tflite` — person/background segmentation through LiteRT.

Face Landmarker is required for face retouch. Person segmentation is optional for face retouch and required only for Body Reshape. All downloaded models are verified against pinned SHA-256 hashes. The application uses bundled copies first and falls back to a verified per-user cache at `%APPDATA%\\HumanPro\\models`.

## Supplied archive review

The supplied model archive contains BlazeFace/FSSD detector variants, face-contour and selfie-segmentation files, and `retouch.tflite`. The latter exposes metadata names such as `image` and `inpainted_image`, so it is treated as an inpainting candidate, not as a skin-retouch model. Its exact model card, tensor contract and redistribution license are not verified; it is not loaded by the application.

The supplied `Fac.rar` contains Android ELF `.so` native libraries. They cannot be used as Windows DLLs. No unverified weights or Android binaries are copied into the Windows package.

## Build and tests

```powershell
py -3.11 -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
pip install -e ".[dev,build]"
ruff check .
pytest -q
```

See `models/manifest.yaml`, `THIRD_PARTY_NOTICES.md` and `docs/architecture.md`.

## 3D LUT color presets

Color looks are applied through the native 3D `.cube` engine only. The color pipeline does not add grain, vignette, glow, blur, softness or other effects.

- Bundled LUTs are stored under `presets/luts/film_mono`, `presets/luts/wedding` and `presets/luts/individual`.
- The color picker groups presets as **Film & Mono**, **Wedding** and **Отдельные пресеты**.
- Use **Добавить LUT** to import a personal 3D `.cube` file. Imported files are validated and saved under the per-user HumanPro data directory.
- Preview, single-photo export and batch export use the same LUT engine.
- 3D LUTs are supported; 1D `.cube` LUTs are rejected with a clear error.


## Editing interface

- The top toolbar contains photo opening, single-photo export and batch export.
- Retouch and color controls are grouped in a right-side editing panel.
- AI face retouch starts only after the user presses **Запустить AI-ретушь**; the retouch amount is adjustable.
- LUT intensity is independently adjustable. LUT preview and export remain available when face detection finds no face or face retouch is not run.
