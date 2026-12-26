from __future__ import annotations

import numpy as np

DEFAULT_POINTS = ((0.0, 0.0), (1.0, 1.0))
CHANNELS = ("master", "red", "green", "blue")


def _normalise_points(points):
    values = sorted((float(x), float(y)) for x, y in points)
    if not values or values[0][0] > 0.0:
        values.insert(0, (0.0, 0.0))
    else:
        values[0] = (0.0, values[0][1])
    if values[-1][0] < 1.0:
        values.append((1.0, 1.0))
    else:
        values[-1] = (1.0, values[-1][1])
    compact = [values[0]]
    for x, y in values[1:]:
        if x - compact[-1][0] >= 0.01:
            compact.append((x, y))
    if len(compact) < 2:
        compact = list(DEFAULT_POINTS)
    return np.asarray(compact, dtype=np.float64)


def monotone_curve_lut(points, size: int = 256) -> np.ndarray:
    """Shape-preserving cubic Hermite curve; never overshoots or reverses."""
    pts = _normalise_points(points)
    x, y = pts[:, 0], np.maximum.accumulate(np.clip(pts[:, 1], 0.0, 1.0))
    h = np.diff(x)
    delta = np.diff(y) / h
    slopes = np.zeros_like(y)
    if len(y) == 2:
        slopes[:] = delta[0]
    else:
        for i in range(1, len(y) - 1):
            if delta[i - 1] <= 0 or delta[i] <= 0:
                slopes[i] = 0.0
            else:
                w1 = 2 * h[i] + h[i - 1]
                w2 = h[i] + 2 * h[i - 1]
                slopes[i] = (w1 + w2) / (w1 / delta[i - 1] + w2 / delta[i])
        slopes[0] = ((2 * h[0] + h[1]) * delta[0] - h[0] * delta[1]) / (h[0] + h[1])
        slopes[-1] = ((2 * h[-1] + h[-2]) * delta[-1] - h[-1] * delta[-2]) / (h[-1] + h[-2])
        slopes[0] = np.clip(slopes[0], 0, 3 * delta[0]) if delta[0] > 0 else 0
        slopes[-1] = np.clip(slopes[-1], 0, 3 * delta[-1]) if delta[-1] > 0 else 0
    grid = np.linspace(0.0, 1.0, size)
    idx = np.clip(np.searchsorted(x, grid, side="right") - 1, 0, len(x) - 2)
    t = (grid - x[idx]) / h[idx]
    t2, t3 = t * t, t * t * t
    result = ((2*t3 - 3*t2 + 1) * y[idx]
              + (t3 - 2*t2 + t) * h[idx] * slopes[idx]
              + (-2*t3 + 3*t2) * y[idx + 1]
              + (t3 - t2) * h[idx] * slopes[idx + 1])
    result = np.maximum.accumulate(np.clip(result, 0.0, 1.0))
    return np.rint(result * 255).astype(np.uint8)


def apply_tone_curves(image: np.ndarray, curves: dict | None = None) -> np.ndarray:
    """Apply master and RGB channel curves to a BGR uint8 image."""
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Tone curves expect an 8-bit, three-channel BGR image")
    curves = curves or {}
    result = image.copy()
    for channel, index in (("blue", 0), ("green", 1), ("red", 2)):
        points = curves.get(channel, DEFAULT_POINTS)
        lut = monotone_curve_lut(points)
        result[..., index] = lut[result[..., index]]
    master = curves.get("master", DEFAULT_POINTS)
    if tuple(map(tuple, master)) != DEFAULT_POINTS:
        lut = monotone_curve_lut(master)
        result = lut[result]
    return result


def apply_exposure(image: np.ndarray, exposure: float = 0.0, tone_mapper: str = "agx") -> np.ndarray:
    """Apply exposure in linear light; positive EV is highlight-compressed in AgX mode."""
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Exposure expects an 8-bit, three-channel BGR image")
    if isinstance(exposure, bool) or not np.isfinite(exposure) or not -5.0 <= float(exposure) <= 5.0:
        raise ValueError("Exposure must be between -5 and 5 EV")
    if tone_mapper not in {"basic", "agx"}:
        raise ValueError(f"Unsupported tone mapper: {tone_mapper}")
    if float(exposure) == 0.0:
        return image
    srgb = image.astype(np.float32) / 255.0
    linear = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    exposed = linear * (2.0 ** float(exposure))
    if tone_mapper == "agx":
        # A restrained filmic shoulder inspired by AgX; preserve the toe and
        # compress only values driven above the diffuse-white region.
        shoulder_start = 0.72
        over = np.maximum(exposed - shoulder_start, 0.0)
        exposed = np.where(
            exposed > shoulder_start,
            shoulder_start + (1.0 - shoulder_start) * (1.0 - np.exp(-over / 1.1)),
            exposed,
        )
    exposed = np.clip(exposed, 0.0, 1.0)
    encoded = np.where(
        exposed <= 0.0031308,
        exposed * 12.92,
        1.055 * np.power(exposed, 1.0 / 2.4) - 0.055,
    )
    return np.rint(np.clip(encoded, 0.0, 1.0) * 255.0).astype(np.uint8)


def estimate_auto_temperature(image: np.ndarray) -> int:
    """Estimate a restrained neutralising temperature correction from midtones."""
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Auto white balance expects an 8-bit, three-channel BGR image")
    sample = image[::max(1, image.shape[0] // 700), ::max(1, image.shape[1] // 700)].astype(np.float32)
    luminance = sample.mean(axis=2)
    chroma = sample.max(axis=2) - sample.min(axis=2)
    valid = (luminance >= 24) & (luminance <= 232) & (chroma <= 105)
    pixels = sample[valid]
    if pixels.shape[0] < 32:
        pixels = sample.reshape(-1, 3)
    blue, _green, red = np.percentile(pixels, 50, axis=0)
    if blue <= 1 or red <= 1:
        return 0
    correction = np.log(float(blue) / float(red)) / 0.44 * 100.0
    return int(np.clip(np.rint(correction), -100, 100))


def apply_white_balance(image: np.ndarray, temperature: int = 0, tint: int = 0) -> np.ndarray:
    """Apply a restrained warm/cool shift in linear-light RGB."""
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("White balance expects an 8-bit, three-channel BGR image")
    temp = float(np.clip(temperature, -100, 100)) / 100.0
    tint_value = float(np.clip(tint, -100, 100)) / 100.0
    rgb = image[..., ::-1].astype(np.float32) / 255.0
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    gains = np.array([1.0 + 0.22 * temp, 1.0 - 0.18 * tint_value, 1.0 - 0.22 * temp], dtype=np.float32)
    linear *= gains
    linear = np.clip(linear, 0.0, 1.0)
    srgb = np.where(linear <= 0.0031308, linear * 12.92, 1.055 * np.power(linear, 1 / 2.4) - 0.055)
    return np.rint(np.clip(srgb, 0.0, 1.0) * 255).astype(np.uint8)[..., ::-1].copy()



def apply_face_white_balance(image: np.ndarray, temperature: int, mask: np.ndarray, strength: int = 100) -> np.ndarray:
    """Apply a warm/cool white-balance correction only through a soft face mask."""
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Face white balance expects an 8-bit BGR image")
    if mask.dtype != np.uint8 or mask.shape != image.shape[:2]:
        raise ValueError("Face mask must be a uint8 array matching image dimensions")
    amount = float(np.clip(strength, 0, 100)) / 100.0
    if amount <= 0.0 or not np.any(mask) or int(np.clip(temperature, -100, 100)) == 0:
        return image.copy()
    corrected = apply_white_balance(image, temperature)
    alpha = (mask.astype(np.float32) / 255.0 * amount)[..., None]
    blended = image.astype(np.float32) * (1.0 - alpha) + corrected.astype(np.float32) * alpha
    return np.clip(np.rint(blended), 0, 255).astype(np.uint8)


def estimate_face_auto_temperature(image: np.ndarray, mask: np.ndarray) -> int:
    """Estimate neutralising temperature using only sufficiently confident face pixels."""
    if mask.dtype != np.uint8 or mask.shape != image.shape[:2]:
        raise ValueError("Face mask must be a uint8 array matching image dimensions")
    pixels = image[mask >= 96]
    if pixels.shape[0] < 32:
        raise ValueError("Not enough face pixels for automatic white balance")
    return estimate_auto_temperature(pixels.reshape(-1, 1, 3))
