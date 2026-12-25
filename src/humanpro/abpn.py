from __future__ import annotations

import os
from collections.abc import Callable
from threading import Lock
from typing import Protocol

import cv2
import numpy as np

from humanpro.model_manager import download_asset

SMOOTH_SIZE = 512
BLEMISH_SIZE = 768
_ENGINE_INIT_LOCK = Lock()
_ENGINE_INSTANCE: ABPNRetouchEngine | None = None


class ABPNInferenceBackend(Protocol):
    """Backend boundary for normalized ABPN tensors; pixel processing stays AP-owned."""

    def infer(self, model: str, input_tensor: np.ndarray) -> np.ndarray:
        """Run 'smoothing' or 'blemish' on one normalized HWC float32 tensor."""

    def model_abi(self) -> dict[str, object]:
        """Describe the runtime-observed model tensor ABI."""


class ABPNRetouchEngine:
    """Alibaba DAMO ABPN smoothing + neural blemish detection, LiteRT runtime."""

    def __init__(self, device: str | None = None, smooth_interpreter=None,
                 blemish_interpreter=None,
                 inference_backend: ABPNInferenceBackend | None = None) -> None:
        self._inference_lock = Lock()
        self._backend = inference_backend
        if inference_backend is not None:
            if smooth_interpreter is not None or blemish_interpreter is not None:
                raise ValueError("ABPN: backend нельзя совмещать с injected interpreters")
            self.smooth = self.blemish = None
            self.smooth_input = self.blemish_input = None
            self.smooth_output = self.blemish_output = None
            return
        if smooth_interpreter is None or blemish_interpreter is None:
            try:
                from ai_edge_litert.interpreter import Interpreter
            except ImportError as exc:
                raise RuntimeError("Для ABPN требуется LiteRT. Переустановите HumanPro.") from exc
        else:
            Interpreter = None

        self.smooth = (
            smooth_interpreter
            if smooth_interpreter is not None
            else Interpreter(model_path=str(download_asset("abpn_smooth")), num_threads=4)
        )
        self.blemish = (
            blemish_interpreter
            if blemish_interpreter is not None
            else Interpreter(model_path=str(download_asset("abpn_blemish")), num_threads=4)
        )
        self.smooth.allocate_tensors()
        self.blemish.allocate_tensors()
        self.smooth_input = self._validate_model(self.smooth, (1, SMOOTH_SIZE, SMOOTH_SIZE, 3))
        self.blemish_input = self._validate_model(self.blemish, (1, BLEMISH_SIZE, BLEMISH_SIZE, 3))
        self.smooth_output = self._validate_output(
            self.smooth, (1, SMOOTH_SIZE, SMOOTH_SIZE, 3), "ABPN smoothing"
        )
        self.blemish_output = self._validate_output(
            self.blemish, (1, BLEMISH_SIZE, BLEMISH_SIZE, 1), "ABPN blemish detector"
        )

    @staticmethod
    def _validate_model(interpreter, expected: tuple[int, ...]):
        inputs = interpreter.get_input_details()
        if len(inputs) != 1:
            raise RuntimeError("ABPN: модель должна иметь один вход")
        detail = inputs[0]
        shape = tuple(int(x) for x in detail["shape"])
        if shape != expected or detail["dtype"] != np.float32:
            raise RuntimeError(f"ABPN: несовместимый вход {shape}/{detail['dtype']}, ожидался {expected}/float32")
        return detail

    @staticmethod
    def _validate_output(interpreter, expected: tuple[int, ...], label: str):
        outputs = interpreter.get_output_details()
        if len(outputs) != 1:
            raise RuntimeError(f"{label}: модель должна иметь один выход")
        detail = outputs[0]
        shape = tuple(int(x) for x in detail["shape"])
        dtype = np.dtype(detail["dtype"])
        if shape != expected or dtype != np.dtype(np.float32):
            raise RuntimeError(
                f"{label}: несовместимый выход {shape}/{dtype}, "
                f"ожидался {expected}/float32"
            )
        return detail

    @staticmethod
    def _tensor_metadata(interpreter) -> dict[str, object]:
        def describe(details) -> list[dict[str, object]]:
            result = []
            for detail in details:
                result.append({
                    "name": str(detail.get("name", "")),
                    "index": int(detail["index"]),
                    "shape": [int(value) for value in detail["shape"]],
                    "dtype": np.dtype(detail["dtype"]).name,
                })
            return result

        signatures = None
        get_signatures = getattr(interpreter, "get_signature_list", None)
        if callable(get_signatures):
            try:
                signatures = get_signatures()
            except (RuntimeError, ValueError):
                signatures = None
        return {
            "inputs": describe(interpreter.get_input_details()),
            "outputs": describe(interpreter.get_output_details()),
            "signatures": signatures,
        }

    def model_abi(self) -> dict[str, object]:
        """Return runtime-observed tensor ABI; do not infer signatures from shapes."""
        if self._backend is not None:
            return self._backend.model_abi()
        return {
            "smoothing": self._tensor_metadata(self.smooth),
            "blemish": self._tensor_metadata(self.blemish),
        }

    def close(self) -> None:
        """Release an optional native runtime after all worker threads stop."""
        with self._inference_lock:
            close_backend = getattr(self._backend, "close", None)
            if callable(close_backend):
                close_backend()

    @staticmethod
    def _square_box(box, width: int, height: int):
        coordinates = np.asarray(box, dtype=np.float64)
        if coordinates.shape != (4,) or not np.isfinite(coordinates).all():
            raise ValueError("ABPN: координаты лица должны содержать четыре конечных числа")
        left, top, right, bottom = (float(value) for value in coordinates)
        if right <= left or bottom <= top:
            raise ValueError("ABPN: некорректная геометрия рамки лица")
        face_w, face_h = max(2.0, right-left), max(2.0, bottom-top)
        side = max(8, round(max(face_w * 1.55, face_h * 1.72)))
        cx, cy = (left+right)*0.5, (top+bottom)*0.5 + face_h*0.12
        x0, y0 = round(cx-side/2), round(cy-side/2)
        return x0, y0, x0+side, y0+side

    def _invoke(self, model: str, interpreter, input_detail, output_detail,
                rgb: np.ndarray) -> np.ndarray:
        if model == "smoothing":
            size = SMOOTH_SIZE
        elif model == "blemish":
            size = BLEMISH_SIZE
        else:
            raise ValueError(f"ABPN: неизвестная модель {model}")
        tensor = cv2.resize(
            rgb, (size, size), interpolation=cv2.INTER_AREA
        ).astype(np.float32) / 255.0
        if self._backend is not None:
            output = np.asarray(self._backend.infer(model, tensor), dtype=np.float32)
        else:
            interpreter.set_tensor(input_detail["index"], tensor[None, ...])
            interpreter.invoke()
            output = np.asarray(
                interpreter.get_tensor(output_detail["index"]), dtype=np.float32
            )[0]
        if not np.isfinite(output).all():
            raise RuntimeError("ABPN вернула NaN/Inf")
        return output

    def retouch(self, bgr: np.ndarray, face_mask: np.ndarray,
                face_boxes: list[tuple[float, float, float, float]],
                strength: float = 1.0,
                progress: Callable[[int, int], None] | None = None,
                apply_mask: bool = True) -> np.ndarray:
        # LiteRT Interpreter instances are stateful (set_tensor/invoke/get_tensor).
        # Serialize access because preview, batch and export workers share this engine.
        with self._inference_lock:
            return self._retouch_locked(
                bgr, face_mask, face_boxes, strength=strength, progress=progress,
                apply_mask=apply_mask,
            )

    def _retouch_locked(self, bgr: np.ndarray, face_mask: np.ndarray,
                        face_boxes: list[tuple[float, float, float, float]],
                        strength: float = 1.0,
                        progress: Callable[[int, int], None] | None = None,
                        apply_mask: bool = True) -> np.ndarray:
        if (
            not isinstance(bgr, np.ndarray)
            or bgr.dtype != np.uint8
            or bgr.ndim != 3
            or bgr.shape[2] != 3
            or bgr.shape[0] == 0
            or bgr.shape[1] == 0
        ):
            raise ValueError("ABPN ожидает непустое uint8 BGR изображение")
        if (
            not isinstance(face_mask, np.ndarray)
            or face_mask.dtype != np.uint8
            or face_mask.shape != bgr.shape[:2]
        ):
            raise ValueError("ABPN ожидает маску uint8 того же размера, что изображение")
        try:
            requested_strength = float(strength)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("ABPN: сила ретуши должна быть конечным числом") from exc
        if not np.isfinite(requested_strength):
            raise ValueError("ABPN: сила ретуши должна быть конечным числом")
        amount = float(np.clip(requested_strength, 0.0, 1.0))
        if amount <= 0 or not face_boxes:
            return bgr.copy()

        result = bgr.copy()
        height, width = bgr.shape[:2]
        for face_index, box in enumerate(face_boxes, start=1):
            x0, y0, x1, y1 = self._square_box(box, width, height)
            dx0, dy0, dx1, dy1 = max(0,x0), max(0,y0), min(width,x1), min(height,y1)
            if dx1 <= dx0 or dy1 <= dy0:
                continue
            pl, pt, pr, pb = dx0-x0, dy0-y0, x1-dx1, y1-dy1
            crop = bgr[dy0:dy1, dx0:dx1]
            if any((pl,pt,pr,pb)):
                crop = cv2.copyMakeBorder(crop, pt,pb,pl,pr,cv2.BORDER_REPLICATE)
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

            smooth_layer = self._invoke(
                "smoothing", self.smooth, self.smooth_input, self.smooth_output, rgb
            )
            if smooth_layer.shape != (SMOOTH_SIZE, SMOOTH_SIZE, 3):
                raise RuntimeError(f"ABPN smoothing output shape: {smooth_layer.shape}")
            source512 = cv2.resize(rgb, (SMOOTH_SIZE, SMOOTH_SIZE),
                                   interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            degree = amount
            mg = np.clip((smooth_layer - 0.5) * degree + 0.5, 0.0, 1.0)
            smoothed = np.clip((1.0 - 2.0*mg) * source512*source512 + 2.0*mg*source512, 0, 1)
            smoothed = cv2.resize(np.uint8(np.rint(smoothed*255)),
                                  (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_CUBIC)
            smoothed = cv2.cvtColor(smoothed, cv2.COLOR_RGB2BGR)

            blemish_map = self._invoke(
                "blemish", self.blemish, self.blemish_input, self.blemish_output, rgb
            )
            if blemish_map.shape != (BLEMISH_SIZE, BLEMISH_SIZE, 1):
                raise RuntimeError(f"ABPN blemish output shape: {blemish_map.shape}")
            probability = cv2.resize(blemish_map[..., 0], (crop.shape[1], crop.shape[0]),
                                     interpolation=cv2.INTER_LINEAR)
            # The released detector marks blemishes; Telea is the explicit
            # classical fill stage because the public LiteRT package has no inpainting net.
            soft = np.clip((probability - 0.35) / 0.15, 0.0, 1.0)
            blemish_mask = np.uint8(probability > 0.35) * 255
            if np.any(blemish_mask):
                repaired = cv2.inpaint(smoothed, blemish_mask, 3, cv2.INPAINT_TELEA)
                blend = cv2.GaussianBlur(soft, (0,0), 1.0)[...,None] * amount
                smoothed = np.uint8(np.clip(
                    smoothed.astype(np.float32)*(1-blend) + repaired.astype(np.float32)*blend,
                    0,255
                ))

            sx0, sy0 = pl, pt
            sx1, sy1 = sx0 + dx1-dx0, sy0 + dy1-dy0
            generated = smoothed[sy0:sy1,sx0:sx1]
            if apply_mask:
                alpha = face_mask[dy0:dy1, dx0:dx1].astype(np.float32) / 255.0
                alpha = cv2.GaussianBlur(alpha, (0, 0), 1.2)
                alpha = np.clip(alpha * amount, 0, 1)[..., None]
                original = result[dy0:dy1, dx0:dx1].astype(np.float32)
                result[dy0:dy1, dx0:dx1] = np.uint8(np.clip(
                    np.rint(original * (1 - alpha) + generated.astype(np.float32) * alpha),
                    0, 255,
                ))
            else:
                result[dy0:dy1, dx0:dx1] = generated
            if progress:
                progress(face_index, len(face_boxes))
        return result


def _create_abpn_engine() -> ABPNRetouchEngine:
    backend_name = os.environ.get("AP_ABPN_BACKEND", "python").strip().lower()
    if backend_name == "python":
        return ABPNRetouchEngine()
    if backend_name != "native":
        raise RuntimeError(
            f"Неизвестный AP_ABPN_BACKEND={backend_name!r}; используйте python или native"
        )

    library_path = os.environ.get("AP_ABPN_NATIVE_LIBRARY", "").strip()
    if not library_path:
        raise RuntimeError(
            "Для AP_ABPN_BACKEND=native задайте AP_ABPN_NATIVE_LIBRARY "
            "с путём к libap_litert_smoke (DLL/SO/DYLIB)"
        )

    # Import ctypes adapter only when explicitly selected. Python LiteRT remains
    # the zero-configuration production default on machines without the cdylib.
    from humanpro.abpn_native import NativeABPNBackend

    backend = NativeABPNBackend(
        library_path,
        download_asset("abpn_smooth"),
        download_asset("abpn_blemish"),
    )
    return ABPNRetouchEngine(inference_backend=backend)


def get_abpn_engine() -> ABPNRetouchEngine:
    global _ENGINE_INSTANCE
    with _ENGINE_INIT_LOCK:
        if _ENGINE_INSTANCE is None:
            _ENGINE_INSTANCE = _create_abpn_engine()
        return _ENGINE_INSTANCE


def close_abpn_engine() -> None:
    """Release the process-wide ABPN runtime during orderly application exit."""
    global _ENGINE_INSTANCE
    with _ENGINE_INIT_LOCK:
        engine, _ENGINE_INSTANCE = _ENGINE_INSTANCE, None
        if engine is not None:
            engine.close()
