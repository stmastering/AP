# HumanPro Rust architecture

Status: proposed foundation, 2026-12-20. Scope: full application rewrite. Python remains the behavioral reference during migration.

## Workspace boundaries

- humanpro-core: documents, non-destructive edit state, recipes and history.
- humanpro-imaging: pixel buffers, codecs and color/image algorithms.
- humanpro-ai: MediaPipe face landmarks, BiSeNet masks, ABPN inference and retouch orchestration.
- humanpro-raw: LibRaw boundary.
- humanpro-batch: cancellable batch job domain and scheduling.
- humanpro-storage: recipes, preferences and cache metadata.
- humanpro-ui: egui views and interaction only.
- humanpro-app: composition root and executable.

## Portrait AI execution

PortraitAiPipeline owns three independent adapters: FaceLandmarker, FaceParser and RetouchEngine. Detection runs on a frame capped at 2048px, then performs full-frame detection, small-frame 2x recovery, or overlapping 768px 2x tiles. Detections are mapped to the source normalized coordinate system, deduplicated largest-first at IoU 0.35, and capped at 50 faces.

Each face is parsed independently by BiSeNet. The 19-class label map is resized with nearest-neighbor; skin/nose/neck classes are retained, ears are softened, and semantic plus landmark-derived eye/brow/lip protection is applied before feathering. Per-face masks are max-composited into one full-frame alpha map.

Retouch receives that mask and the source-pixel face boxes. LiteRT runs the two original ABPN models; smoothing and blemish maps are combined with Telea inpainting and soft compositing. Preview and export must call the same pipeline.

## Non-destructive image rendering

Source pixels remain immutable. Edits are represented by versioned recipes. Preview and export share ordered operation definitions. Color space, transfer function, alpha semantics, orientation, metadata, and algorithm versions must be explicit before color-critical processing is enabled.

## Compatibility gate

Keep the Python implementation and its model assets unchanged until golden fixtures prove parity for detector boxes, semantic labels, skin masks, ABPN intermediate maps, inpainting, and final exports. Model and runtime downloads must be explicit and checksum-verified; installed model assets work offline.
