from __future__ import annotations

from itertools import pairwise

import cv2
import numpy as np


def _validate_image(image: np.ndarray) -> None:
    if (
        not isinstance(image, np.ndarray)
        or image.dtype != np.uint8
        or image.ndim != 3
        or image.shape[2] != 3
        or image.size == 0
    ):
        raise ValueError("image must be a non-empty uint8 BGR image")


def denoise_image(
    image: np.ndarray,
    luminance: int = 0,
    color: int = 0,
) -> np.ndarray:
    """Edge-aware local denoise for interactive previews and full-resolution export.

    Zero values are a true no-op. The strength scale is intentionally conservative:
    facial texture and fine detail should survive moderate settings.
    """
    _validate_image(image)
    for name, value in (("luminance", luminance), ("color", color)):
        if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 100:
            raise ValueError(f"{name} must be an integer between 0 and 100")
    if luminance == 0 and color == 0:
        return image.copy()

    # OpenCV's colored NLM keeps luma and chroma strengths independent.
    h = float(luminance) * 0.12
    h_color = float(color) * 0.12
    return cv2.fastNlMeansDenoisingColored(
        image, None, h, h_color, templateWindowSize=7, searchWindowSize=17
    )


def sharpen_image(image: np.ndarray, amount: int = 0, radius: int = 2) -> np.ndarray:
    """Detail sharpening with an edge-protection mask to reduce halos and noise."""
    _validate_image(image)
    if isinstance(amount, bool) or not isinstance(amount, int) or not 0 <= amount <= 100:
        raise ValueError("amount must be an integer between 0 and 100")
    if isinstance(radius, bool) or not isinstance(radius, int) or not 1 <= radius <= 5:
        raise ValueError("radius must be an integer between 1 and 5")
    if amount == 0:
        return image.copy()

    sigma = 0.6 + radius * 0.55
    source = image.astype(np.float32)
    blurred = cv2.GaussianBlur(source, (0, 0), sigmaX=sigma, sigmaY=sigma)
    detail = source - blurred
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edge = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    protection = np.clip(np.abs(edge) / 48.0, 0.0, 1.0)
    # Preserve subtle texture in smooth regions but limit high-contrast halos.
    gain = (amount / 100.0) * (0.65 + 0.35 * protection)
    result = source + detail * gain[..., None]
    return np.clip(np.rint(result), 0, 255).astype(np.uint8)


def apply_tone_curves(
    image: np.ndarray,
    master: tuple[tuple[int, int], ...] = ((0, 0), (255, 255)),
    red: tuple[tuple[int, int], ...] = ((0, 0), (255, 255)),
    green: tuple[tuple[int, int], ...] = ((0, 0), (255, 255)),
    blue: tuple[tuple[int, int], ...] = ((0, 0), (255, 255)),
) -> np.ndarray:
    """Apply editable 8-bit master and RGB curves using monotonic interpolation."""
    _validate_image(image)
    curves = (("master", master), ("red", red), ("green", green), ("blue", blue))
    lut_cache: dict[str, np.ndarray] = {}
    for name, points in curves:
        if not isinstance(points, tuple) or len(points) < 2:
            raise ValueError(f"{name} curve must contain at least two points")
        xs: list[int] = []
        ys: list[int] = []
        for point in points:
            if not isinstance(point, tuple) or len(point) != 2:
                raise ValueError(f"{name} curve points must be (x, y) tuples")
            x, y = point
            if any(isinstance(v, bool) or not isinstance(v, int) or not 0 <= v <= 255 for v in (x, y)):
                raise ValueError(f"{name} curve coordinates must be integers between 0 and 255")
            xs.append(x)
            ys.append(y)
        if xs[0] != 0 or xs[-1] != 255 or any(a >= b for a, b in pairwise(xs)):
            raise ValueError(f"{name} curve x coordinates must increase from 0 to 255")
        lut_cache[name] = np.clip(
            np.rint(np.interp(np.arange(256), xs, ys)), 0, 255
        ).astype(np.uint8)

    if all(np.array_equal(lut_cache[name], np.arange(256, dtype=np.uint8)) for name, _ in curves):
        return image.copy()

    result = cv2.LUT(image, lut_cache["master"])
    # OpenCV BGR channel order.
    result[..., 2] = cv2.LUT(result[..., 2], lut_cache["red"])
    result[..., 1] = cv2.LUT(result[..., 1], lut_cache["green"])
    result[..., 0] = cv2.LUT(result[..., 0], lut_cache["blue"])
    return np.ascontiguousarray(result)
