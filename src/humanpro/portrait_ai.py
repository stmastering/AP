from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from humanpro.onnx_runtime import create_session, run_inference


class LiteRTPersonSegmenter:
    """Local person mask for optional body reshaping."""

    def __init__(self, model_path: Path) -> None:
        try:
            from ai_edge_litert.interpreter import Interpreter
        except ImportError as exc:
            raise RuntimeError("LiteRT не установлен. Переустановите HumanPro.") from exc
        self.interpreter = Interpreter(model_path=str(model_path), num_threads=4)
        self.interpreter.allocate_tensors()
        self.inputs = self.interpreter.get_input_details()
        self.outputs = self.interpreter.get_output_details()
        if len(self.inputs) != 1 or not self.outputs:
            raise RuntimeError("Неожиданная структура модели сегментации человека")
        shape = self.inputs[0]["shape"]
        if len(shape) != 4 or shape[0] != 1 or shape[-1] != 3:
            raise RuntimeError(f"Неподдерживаемая форма входа модели: {shape}")
        self.input_height, self.input_width = int(shape[1]), int(shape[2])
        probe = self.predict(np.zeros((64, 64, 3), dtype=np.uint8))
        if probe.shape != (64, 64) or not np.isfinite(probe).all():
            raise RuntimeError("Самопроверка сегментационной модели не пройдена")
        self.self_test_passed = True

    def predict(self, bgr: np.ndarray) -> np.ndarray:
        resized = cv2.resize(
            cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
            (self.input_width, self.input_height), interpolation=cv2.INTER_AREA,
        )
        detail = self.inputs[0]
        dtype = detail["dtype"]
        if np.issubdtype(dtype, np.floating):
            tensor = resized.astype(dtype) / 255.0
        else:
            scale, zero_point = detail.get("quantization", (0.0, 0))
            if not scale:
                raise RuntimeError("У входа модели отсутствуют параметры квантования")
            tensor = np.clip(
                np.round(resized.astype(np.float32) / (scale * 255.0) + zero_point),
                np.iinfo(dtype).min, np.iinfo(dtype).max,
            ).astype(dtype)
        self.interpreter.set_tensor(detail["index"], tensor[None, ...])
        self.interpreter.invoke()
        mask = person_probability(self.interpreter.get_tensor(self.outputs[0]["index"]))
        return cv2.resize(mask, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_LINEAR)


def person_probability(output: np.ndarray) -> np.ndarray:
    tensor = np.asarray(output, dtype=np.float32)
    if tensor.ndim == 4 and tensor.shape[0] == 1 and tensor.shape[-1] == 2:
        logits = tensor[0]
        logits -= np.max(logits, axis=-1, keepdims=True)
        probabilities = np.exp(logits)
        probabilities /= np.sum(probabilities, axis=-1, keepdims=True)
        return np.clip(probabilities[..., 1], 0.0, 1.0)
    if tensor.ndim == 4 and tensor.shape[0] == 1 and tensor.shape[1] == 2:
        logits = np.moveaxis(tensor[0], 0, -1)
        logits -= np.max(logits, axis=-1, keepdims=True)
        probabilities = np.exp(logits)
        probabilities /= np.sum(probabilities, axis=-1, keepdims=True)
        return np.clip(probabilities[..., 1], 0.0, 1.0)
    mask = np.squeeze(tensor)
    if mask.ndim != 2:
        raise RuntimeError(f"Неожиданная форма маски сегментации: {tensor.shape}")
    if mask.min() < 0.0 or mask.max() > 1.0:
        mask = 1.0 / (1.0 + np.exp(-np.clip(mask, -30, 30)))
    return np.clip(mask, 0.0, 1.0)


class BiSeNetFaceParser:
    """BiSeNet ResNet18 v2 semantic face parsing through ONNX Runtime CPU."""

    INPUT_SIZE = 512
    SKIN_CLASSES = (1, 10, 14)  # skin, nose, neck
    EAR_CLASSES = (7, 8)

    def __init__(self, model_path: Path, session=None) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError("ONNX Runtime не установлен.") from exc
        if session is None:
            if not model_path.is_file():
                raise RuntimeError(f"Не найдена модель сегментации кожи: {model_path}")
            session = create_session(ort, model_path, prefer_gpu=True)
        self.session = session
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        shape = self.session.get_inputs()[0].shape
        if len(shape) != 4 or shape[1] != 3 or shape[2] != 512 or shape[3] != 512:
            raise RuntimeError(f"Неподдерживаемая форма входа BiSeNet: {shape}")
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def predict_labels(self, bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(
            cv2.resize(bgr, (self.INPUT_SIZE, self.INPUT_SIZE), interpolation=cv2.INTER_LINEAR),
            cv2.COLOR_BGR2RGB,
        ).astype(np.float32) / 255.0
        tensor = ((rgb - self.mean) / self.std).transpose(2, 0, 1)[None, ...]
        output = run_inference(
            self.session, [self.output_name], {self.input_name: tensor}
        )[0]
        logits = np.asarray(output)
        if logits.ndim != 4 or logits.shape[0] != 1 or logits.shape[1] != 19:
            raise RuntimeError(f"Неожиданная форма выхода BiSeNet: {logits.shape}")
        labels = logits[0].argmax(axis=0).astype(np.uint8)
        return cv2.resize(
            labels, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST
        )




def exclude_lip_contours(
    mask: np.ndarray,
    contours: list[np.ndarray],
    guard_width: int = 9,
) -> np.ndarray:
    """Remove lip interiors and a safety margin from a grayscale skin mask."""
    if mask.ndim != 2 or mask.dtype != np.uint8:
        raise ValueError("Ожидается одноканальная маска uint8")
    if guard_width < 0:
        raise ValueError("Ширина защитной зоны не может быть отрицательной")
    result = mask.copy()
    if not contours:
        return result
    guard = np.zeros(mask.shape, dtype=np.uint8)
    valid = [np.asarray(points, dtype=np.int32).reshape(-1, 2)
             for points in contours if np.asarray(points).size >= 6]
    if not valid:
        return result
    cv2.fillPoly(guard, valid, 255)
    if guard_width:
        size = guard_width * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        guard = cv2.dilate(guard, kernel)
    result[guard > 0] = 0
    return result



def skin_alpha_from_labels(labels: np.ndarray) -> np.ndarray:
    """Select skin, nose and neck; retain outer ears at a gentler intensity."""
    if labels.ndim != 2:
        raise ValueError("Ожидается одноканальная карта классов BiSeNet")
    alpha = np.isin(labels, BiSeNetFaceParser.SKIN_CLASSES).astype(np.float32)
    alpha[np.isin(labels, BiSeNetFaceParser.EAR_CLASSES)] = 0.28
    return alpha


class FaceMasker:
    """Face Landmarker for crop localization + dense BiSeNet skin/neck parsing."""

    _EYE_BROW_LIP_LABELS = (2, 3, 4, 5, 6, 9, 11, 12, 13)
    _FEATURE_LANDMARKS = (
        (33, 160, 158, 133, 153, 144, 145, 163, 7, 246, 161, 159, 157, 173),
        (362, 385, 387, 263, 373, 380, 374, 390, 249, 466, 388, 386, 384, 398),
        (70, 63, 105, 66, 107, 55, 65, 52, 53, 46),
        (336, 296, 334, 293, 300, 285, 295, 282, 283, 276),
        (61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 308,
         324, 318, 402, 317, 14, 87, 178, 88, 95, 78),
    )

    def __init__(self, model_path: Path, parsing_model_path: Path | None = None) -> None:
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision
        except ImportError as exc:
            raise RuntimeError(
                f"Не удалось импортировать MediaPipe Face Landmarker ({type(exc).__name__}: {exc})."
            ) from exc
        if parsing_model_path is None:
            raise RuntimeError("Для ретуши требуется BiSeNet ResNet18 v2 ONNX.")
        # Read through Python's Unicode-aware filesystem API. Passing a path
        # containing Cyrillic characters to MediaPipe's native Windows file
        # reader can fail even when the file exists and is readable by Python.
        try:
            model_bytes = model_path.read_bytes()
        except OSError as exc:
            raise RuntimeError(
                f"Не удалось прочитать модель Face Landmarker: {model_path} ({exc})"
            ) from exc
        if not model_bytes:
            raise RuntimeError(f"Файл модели Face Landmarker пуст: {model_path}")
        self._mp = mp
        self._mesh = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_buffer=model_bytes),
                running_mode=vision.RunningMode.IMAGE,
                num_faces=50,
                min_face_detection_confidence=0.18,
                min_face_presence_confidence=0.18,
            )
        )
        self.parser = BiSeNetFaceParser(parsing_model_path)

    @staticmethod
    def _face_crop(image: np.ndarray, landmarks) -> tuple[np.ndarray, tuple[int, int, int, int]]:
        height, width = image.shape[:2]
        xs = np.array([point.x * width for point in landmarks], dtype=np.float32)
        ys = np.array([point.y * height for point in landmarks], dtype=np.float32)
        left, right = float(xs.min()), float(xs.max())
        top, bottom = float(ys.min()), float(ys.max())
        face_w, face_h = max(2.0, right - left), max(2.0, bottom - top)
        side = max(2, round(max(face_w * 1.42, face_h * 1.58)))
        center_x = (left + right) * 0.5
        center_y = (top + bottom) * 0.5 + face_h * 0.16
        x0 = round(center_x - side * 0.5)
        y0 = round(center_y - side * 0.5)
        x1, y1 = x0 + side, y0 + side
        clipped_x0, clipped_y0 = max(0, x0), max(0, y0)
        clipped_x1, clipped_y1 = min(width, x1), min(height, y1)
        pad_left, pad_top = clipped_x0 - x0, clipped_y0 - y0
        pad_right, pad_bottom = x1 - clipped_x1, y1 - clipped_y1
        crop = image[clipped_y0:clipped_y1, clipped_x0:clipped_x1]
        if any((pad_left, pad_top, pad_right, pad_bottom)):
            crop = cv2.copyMakeBorder(
                crop, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_REPLICATE
            )
        return crop, (x0, y0, x1, y1)

    @staticmethod
    def _tile_starts(length: int, tile: int, overlap: float = 0.25) -> list[int]:
        if length <= tile:
            return [0]
        step = max(1, round(tile * (1.0 - overlap)))
        starts = list(range(0, length - tile + 1, step))
        if starts[-1] != length - tile:
            starts.append(length - tile)
        return starts

    @staticmethod
    def _landmark_box(landmarks) -> tuple[float, float, float, float]:
        xs = [point.x for point in landmarks]
        ys = [point.y for point in landmarks]
        return min(xs), min(ys), max(xs), max(ys)

    @staticmethod
    def _box_iou(a: tuple[float, float, float, float],
                 b: tuple[float, float, float, float]) -> float:
        left, top = max(a[0], b[0]), max(a[1], b[1])
        right, bottom = min(a[2], b[2]), min(a[3], b[3])
        intersection = max(0.0, right - left) * max(0.0, bottom - top)
        area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
        area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
        union = area_a + area_b - intersection
        return intersection / union if union > 0 else 0.0

    def _detect_face_landmarks(self, bgr: np.ndarray) -> list:
        height, width = bgr.shape[:2]
        scale = min(1.0, 2048.0 / max(width, height))
        frame = (
            cv2.resize(bgr, (round(width * scale), round(height * scale)),
                       interpolation=cv2.INTER_AREA)
            if scale < 1.0 else bgr
        )
        frame_h, frame_w = frame.shape[:2]
        candidates = []

        def detect(image: np.ndarray, offset_x: int = 0, offset_y: int = 0,
                   source_scale: float = 1.0) -> None:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            result = self._mesh.detect(self._mp.Image(
                image_format=self._mp.ImageFormat.SRGB,
                data=np.ascontiguousarray(rgb),
            ))
            for face in result.face_landmarks or []:
                # Store every detection in the original image's normalized coordinates.
                mapped = [
                    SimpleNamespace(
                        x=(offset_x + point.x * image.shape[1] / source_scale) / frame_w,
                        y=(offset_y + point.y * image.shape[0] / source_scale) / frame_h,
                    )
                    for point in face
                ]
                if len(mapped) > 466:
                    candidates.append(mapped)

        detect(frame)
        # A low-resolution group photo may fit into one 1024px frame while
        # individual faces remain too small. Run an enlarged full-frame pass
        # before tiled detection so those faces get a second chance.
        tile_size = 768
        upscale = 2.0
        if frame_h <= tile_size and frame_w <= tile_size:
            enlarged_frame = cv2.resize(
                frame, None, fx=upscale, fy=upscale,
                interpolation=cv2.INTER_CUBIC,
            )
            detect(enlarged_frame, source_scale=upscale)
        # Overlapping, enlarged tiles recover small faces that are missed in a
        # full-frame group shot. Detections are mapped back before de-duplication.
        for y in self._tile_starts(frame_h, tile_size):
            for x in self._tile_starts(frame_w, tile_size):
                tile = frame[y:min(y + tile_size, frame_h),
                             x:min(x + tile_size, frame_w)]
                if tile.shape[0] == frame_h and tile.shape[1] == frame_w:
                    continue
                enlarged = cv2.resize(
                    tile, None, fx=upscale, fy=upscale,
                    interpolation=cv2.INTER_CUBIC,
                )
                detect(enlarged, x, y, upscale)

        candidates.sort(
            key=lambda face: (
                (self._landmark_box(face)[2] - self._landmark_box(face)[0])
                * (self._landmark_box(face)[3] - self._landmark_box(face)[1])
            ),
            reverse=True,
        )
        unique = []
        boxes = []
        for face in candidates:
            box = self._landmark_box(face)
            if any(self._box_iou(box, kept) >= 0.35 for kept in boxes):
                continue
            unique.append(face)
            boxes.append(box)
            if len(unique) >= 50:
                break
        return unique

    def _boxes_from_faces(self, bgr: np.ndarray, faces: list) -> list[tuple[float, float, float, float]]:
        height, width = bgr.shape[:2]
        boxes = []
        for landmarks in faces:
            left, top, right, bottom = self._landmark_box(landmarks)
            boxes.append((
                max(0.0, left * width),
                max(0.0, top * height),
                min(float(width), right * width),
                min(float(height), bottom * height),
            ))
        return boxes

    def face_boxes(self, bgr: np.ndarray) -> list[tuple[float, float, float, float]]:
        """Return deduplicated face boxes in source-image pixel coordinates."""
        return self._boxes_from_faces(bgr, self._detect_face_landmarks(bgr))

    def mask_and_boxes(
        self, bgr: np.ndarray
    ) -> tuple[np.ndarray, list[tuple[float, float, float, float]]]:
        """Detect faces once and reuse the same landmarks for mask and inference boxes."""
        faces = self._detect_face_landmarks(bgr)
        return self._mask_from_faces(bgr, faces), self._boxes_from_faces(bgr, faces)

    def mask(self, bgr: np.ndarray) -> np.ndarray:
        return self._mask_from_faces(bgr, self._detect_face_landmarks(bgr))

    def _mask_from_faces(self, bgr: np.ndarray, faces: list) -> np.ndarray:
        height, width = bgr.shape[:2]
        if not faces:
            return np.zeros((height, width), dtype=np.uint8)

        # Store the full-resolution composite mask as uint8 (1 byte/pixel),
        # not float32 (4 bytes/pixel); face-local parsing remains float32.
        mask = np.zeros((height, width), dtype=np.uint8)
        for landmarks in faces:
            # Convert reduced-preview landmarks back to original coordinates.
            crop, (x0, y0, x1, y1) = self._face_crop(bgr, landmarks)
            labels = self.parser.predict_labels(crop)
            # Outer ear skin is retained gently; earrings and inner facial details
            # remain excluded by class selection.
            skin = skin_alpha_from_labels(labels)
            protected = np.isin(labels, self._EYE_BROW_LIP_LABELS).astype(np.uint8)
            crop_h, crop_w = crop.shape[:2]
            for indices in self._FEATURE_LANDMARKS:
                points = np.array(
                    [(int(landmarks[i].x * width - x0),
                      int(landmarks[i].y * height - y0)) for i in indices],
                    dtype=np.int32,
                )
                cv2.fillPoly(protected, [cv2.convexHull(points)], 1)
            guard_size = max(3, round(min(crop_h, crop_w) * 0.012) | 1)
            guard_kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (guard_size, guard_size)
            )
            protected = cv2.dilate(protected, guard_kernel)
            soft = cv2.GaussianBlur(skin, (0, 0), sigmaX=2.2)
            soft[protected > 0] = 0.0
            # Keep the transition feather inside the parsed crop, not over eyes/lips.
            dst_x0, dst_y0 = max(0, x0), max(0, y0)
            dst_x1, dst_y1 = min(width, x1), min(height, y1)
            if dst_x1 <= dst_x0 or dst_y1 <= dst_y0:
                continue
            src_x0, src_y0 = dst_x0 - x0, dst_y0 - y0
            src_x1, src_y1 = src_x0 + dst_x1 - dst_x0, src_y0 + dst_y1 - dst_y0
            region = np.rint(np.clip(
                soft[src_y0:src_y1, src_x0:src_x1], 0.0, 1.0
            ) * 255).astype(np.uint8)
            mask[dst_y0:dst_y1, dst_x0:dst_x1] = np.maximum(
                mask[dst_y0:dst_y1, dst_x0:dst_x1], region
            )
        return mask

    def close(self) -> None:
        self._mesh.close()


def build_portrait_mask(
    bgr: np.ndarray,
    face_masker: FaceMasker,
    segmenter: LiteRTPersonSegmenter | None = None,
) -> np.ndarray:
    # BiSeNet already separates face skin, nose, neck and ears from all
    # non-skin regions. Do not intersect it with the old oval/person mask:
    # that intersection was clipping the forehead and side skin.
    return face_masker.mask(bgr)
