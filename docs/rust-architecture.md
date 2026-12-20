# HumanPro Rust architecture

Status: foundation and portrait-AI runtime adapters in progress. Python remains the behavioral reference.

## Workspace boundaries
- humanpro-core: documents, non-destructive edit state, recipes and history.
- humanpro-imaging: pixel buffers, raster codecs and image algorithms.
- humanpro-models: offline model resolution, signature checks and pinned SHA-256 verification.
- humanpro-ai: MediaPipe face landmarks, BiSeNet masks, ABPN inference and retouch orchestration.
- humanpro-raw: LibRaw boundary.
- humanpro-batch: cancellable batch job domain and scheduling.
- humanpro-storage: recipes, preferences and cache metadata.
- humanpro-ui: egui views and interaction only.
- humanpro-app: composition root and executable.

## Portrait AI execution
PortraitAiPipeline owns three adapters: FaceLandmarker, FaceParser and RetouchEngine. Detection runs on a frame capped at 2048px, then performs full-frame detection, small-frame 2x recovery, or overlapping 768px 2x tiles. Detections map to source normalized coordinates, are deduplicated largest-first at IoU 0.35, and capped at 50 faces.

Each face is parsed independently by BiSeNet. The 19-class label map is resized with nearest-neighbor; skin/nose/neck classes are retained, ears are softened, and semantic plus convex-hull landmark-derived eye/brow/lip protection is applied before feathering. Per-face masks are max-composited into one full-frame alpha map.

Retouch receives that mask and source-pixel face boxes. LiteRT runs the two original ABPN models; smoothing and blemish maps are combined with Telea inpainting and soft compositing. Preview and export must call the same pipeline.

## Model integrity and offline behavior
All four existing models are required. humanpro-models resolves the model bundle from the executable-relative portable folders or HUMANPRO_MODEL_DIR, validates file signatures and pinned SHA-256 hashes, and performs no downloads. The MediaPipe and ONNX Runtime native DLLs are separately packaged application dependencies.

## Non-destructive rendering
Source pixels remain immutable. Edits are represented by versioned recipes. Preview and export share ordered operation definitions. Color space, transfer function, alpha semantics, orientation, metadata, and algorithm versions must be explicit before color-critical processing is enabled.

## Compatibility gate
Keep Python and its model assets unchanged until golden fixtures prove parity for detector boxes, semantic labels, skin masks, ABPN intermediate maps, inpainting and final exports.
