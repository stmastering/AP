from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np

from humanpro.abpn import get_abpn_engine
from humanpro.edit_recipe import EditRecipe
from humanpro.effects_engine import denoise_image, sharpen_image
from humanpro.image_ops import blend_masked_tiled
from humanpro.lut_engine import apply_lut
from humanpro.model_manager import download_asset
from humanpro.portrait_ai import FaceMasker
from humanpro.tone_engine import (
    apply_exposure,
    apply_face_white_balance,
    apply_tone_curves,
    apply_white_balance,
)

ProgressCallback = Callable[[int, str], None]


class RecipeRenderer:
    """Shared full-resolution renderer used by single and batch exports.

    Model instances are lazy and reused across a batch. All pixel operations
    consume the same immutable EditRecipe, independent of UI or worker type.
    """

    def __init__(self) -> None:
        self._masker: FaceMasker | None = None
        self._engine = None

    def _report(self, callback: ProgressCallback | None, value: int, message: str) -> None:
        if callback is not None:
            callback(value, message)

    def _get_masker(self) -> FaceMasker:
        if self._masker is None:
            self._masker = FaceMasker(
                download_asset("face_landmarker"), download_asset("face_parsing")
            )
        return self._masker

    def render(
        self,
        image: np.ndarray,
        recipe: EditRecipe,
        progress: ProgressCallback | None = None,
    ) -> np.ndarray:
        if (
            not isinstance(image, np.ndarray)
            or image.dtype != np.uint8
            or image.ndim != 3
            or image.shape[2] != 3
            or image.shape[0] == 0
            or image.shape[1] == 0
        ):
            raise ValueError("Source image must be a non-empty uint8 BGR array")

        result = image.copy()
        face_mask = None
        if recipe.retouch_enabled or recipe.face_temperature:
            self._report(progress, 5, "Анализ лица")
            try:
                face_mask, boxes = self._get_masker().mask_and_boxes(image)
            except (OSError, ValueError, RuntimeError, cv2.error) as exc:
                face_mask = None
                boxes = []
                if recipe.retouch_enabled:
                    raise RuntimeError(
                        f"AI-ретушь не выполнена: анализ лица завершился ошибкой: {exc}"
                    ) from exc
                self._report(progress, 30, f"Анализ лица пропущен • {exc}")

            if recipe.retouch_enabled and boxes:
                self._report(progress, 30, "AI-ретушь")
                if self._engine is None:
                    self._engine = get_abpn_engine()
                result = self._engine.retouch(
                    image,
                    face_mask,
                    boxes,
                    strength=1.0,
                    progress=lambda done, count: self._report(
                        progress,
                        30 + round(55 * done / max(1, count)),
                        f"Ретушь лица {done}/{count}",
                    ),
                    apply_mask=False,
                )
                result = blend_masked_tiled(
                    image, result, face_mask, recipe.retouch_strength
                )
            elif recipe.retouch_enabled:
                self._report(progress, 30, "Лицо не найдено • ретушь пропущена")

        if recipe.lut_id:
            self._report(progress, 90, "Применение LUT")
            result = apply_lut(
                result, recipe.lut_id, recipe.lut_strength, recipe.lut_mode
            )

        result = apply_exposure(result, recipe.exposure, recipe.tone_mapper)
        result = apply_white_balance(result, recipe.temperature, recipe.tint)
        if recipe.face_temperature and face_mask is not None:
            result = apply_face_white_balance(
                result, recipe.face_temperature, face_mask, 100
            )

        result = apply_tone_curves(result, recipe.curves)
        if recipe.noise_luminance or recipe.noise_color:
            self._report(progress, 92, "Шумоподавление")
            result = denoise_image(
                result, recipe.noise_luminance, recipe.noise_color
            )
        if recipe.sharpen_amount:
            self._report(progress, 94, "Резкость")
            result = sharpen_image(result, recipe.sharpen_amount)
        if (
            not isinstance(result, np.ndarray)
            or result.dtype != np.uint8
            or result.shape != image.shape
        ):
            raise ValueError(
                "Rendered image must preserve the source uint8 BGR dimensions"
            )
        return np.ascontiguousarray(result)

    def close(self) -> None:
        if self._masker is not None:
            self._masker.close()
            self._masker = None
        self._engine = None
