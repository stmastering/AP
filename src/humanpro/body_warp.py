from __future__ import annotations

from collections.abc import Iterable, Mapping

import cv2
import numpy as np


def _point(value: object, width: int, height: int) -> tuple[float, float]:
    point = np.asarray(value, dtype=np.float32).reshape(-1)
    if point.size != 2 or not np.isfinite(point).all():
        raise ValueError("operation center must contain two finite coordinates")
    # Recipe coordinates are normalized to [0, 1].
    return float(point[0] * width), float(point[1] * height)


def _number(operation: Mapping[str, object], key: str, default: float) -> float:
    value = float(operation.get(key, default))
    if not np.isfinite(value):
        raise ValueError(f"{key} must be finite")
    return value


def _falloff(x: np.ndarray, y: np.ndarray, cx: float, cy: float,
             rx: float, ry: float) -> np.ndarray:
    rx, ry = max(1.0, abs(rx)), max(1.0, abs(ry))
    distance = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2
    # Compact, smooth radial kernel: zero at and beyond the brush boundary.
    inside = np.clip(1.0 - distance, 0.0, 1.0)
    return inside * inside * (3.0 - 2.0 * inside)


def _frame_falloff(
    x: np.ndarray, y: np.ndarray, frame: object, width: int, height: int,
) -> tuple[np.ndarray, float, float, float, float]:
    bounds = np.asarray(frame, dtype=np.float32).reshape(-1)
    if bounds.size != 4 or not np.isfinite(bounds).all():
        raise ValueError("frame must contain four finite normalized coordinates")
    x0, y0, x1, y1 = np.clip(bounds, 0.0, 1.0)
    if x1 - x0 < 0.01 or y1 - y0 < 0.01:
        raise ValueError("reshape frame must be at least 1% of image size")
    left, top, right, bottom = x0 * width, y0 * height, x1 * width, y1 * height
    cx, cy = (left + right) * 0.5, (top + bottom) * 0.5
    rx, ry = (right - left) * 0.5, (bottom - top) * 0.5
    # Full influence inside the adjustable frame, with a smooth fade outside.
    nx = np.maximum(np.maximum(left - x, x - right), 0.0) / max(1.0, rx * 0.55)
    ny = np.maximum(np.maximum(top - y, y - bottom), 0.0) / max(1.0, ry * 0.55)
    distance = np.maximum(nx, ny)
    fade = np.clip(1.0 - distance, 0.0, 1.0)
    weight = fade * fade * (3.0 - 2.0 * fade)
    weight[(x >= left) & (x <= right) & (y >= top) & (y <= bottom)] = 1.0
    return weight.astype(np.float32), cx, cy, rx, ry


def build_displacement(
    shape: tuple[int, int],
    operations: Iterable[Mapping[str, object]],
) -> tuple[np.ndarray, np.ndarray]:
    """Build a forward displacement field from normalized, ordered recipe ops.

    Supported operations: push, slim, size, width, tall, enlarge and recovery.
    Brush radii are normalized to the shorter image edge. Strengths are
    deliberately bounded to keep the mapping stable on ordinary portraits.
    """
    height, width = shape
    if width < 2 or height < 2:
        raise ValueError("image must be at least 2x2 pixels")
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    dx = np.zeros((height, width), np.float32)
    dy = np.zeros((height, width), np.float32)
    edge = float(min(width, height))

    for operation in operations:
        kind = str(operation.get("type", "")).lower()
        if kind not in {"push", "slim", "size", "width", "tall", "enlarge", "recovery"}:
            raise ValueError(f"unsupported body reshape operation: {kind}")
        if "frame" in operation:
            weight, cx, cy, rx, ry = _frame_falloff(
                xx, yy, operation["frame"], width, height,
            )
            radius = min(rx, ry)
        else:
            cx, cy = _point(operation.get("center", (0.5, 0.5)), width, height)
            radius = float(np.clip(_number(operation, "radius", 0.18), 0.005, 1.0)) * edge
            rx = float(np.clip(_number(operation, "radius_x", radius / edge), 0.005, 1.0)) * edge
            ry = float(np.clip(_number(operation, "radius_y", radius / edge), 0.005, 1.0)) * edge
            weight = _falloff(xx, yy, cx, cy, rx, ry)
        strength = float(np.clip(_number(operation, "strength", 0.25), -1.0, 1.0))
        ox, oy = xx - cx, yy - cy

        if kind == "push":
            direction = np.asarray(operation.get("direction", (1.0, 0.0)), np.float32).reshape(-1)
            if direction.size != 2 or not np.isfinite(direction).all():
                raise ValueError("push direction must contain two finite values")
            norm = float(np.linalg.norm(direction))
            if norm < 1e-6:
                continue
            direction /= norm
            amount = strength * radius
            dx += direction[0] * amount * weight
            dy += direction[1] * amount * weight
        elif kind == "slim":
            # Pull the local horizontal contour toward the brush center.
            dx -= ox * strength * weight
        elif kind in {"size", "enlarge"}:
            factor = strength if kind == "size" else abs(strength)
            dx += ox * factor * weight
            dy += oy * factor * weight
        elif kind == "width":
            dx += ox * strength * weight
        elif kind == "tall":
            dy += oy * strength * weight
        elif kind == "recovery":
            # Recovery is an operation, not a global undo: locally fade the
            # accumulated deformation field back toward the identity map.
            dx *= 1.0 - weight
            dy *= 1.0 - weight

    # Limit extreme accumulated offsets to avoid folds and unstable sampling.
    limit = edge * 0.35
    np.clip(dx, -limit, limit, out=dx)
    np.clip(dy, -limit, limit, out=dy)
    return dx, dy


def apply_body_warp(
    image: np.ndarray,
    subject_mask: np.ndarray,
    operations: Iterable[Mapping[str, object]],
    *,
    lock_background: bool = True,
    feather: float = 0.012,
) -> np.ndarray:
    """Apply local geometric reshape while leaving locked background pixels intact.

    image may be RGB or BGR. subject_mask is a grayscale 0..255 foreground mask.
    Operation centers/radii are normalized to the image dimensions.
    """
    source = np.asarray(image)
    mask = np.asarray(subject_mask)
    if source.ndim != 3 or source.shape[2] != 3:
        raise ValueError("image must have shape HxWx3")
    if mask.ndim != 2 or mask.shape != source.shape[:2]:
        raise ValueError("subject_mask must be grayscale and match image dimensions")
    if not np.issubdtype(source.dtype, np.number):
        raise ValueError("image must contain numeric pixel values")

    dx, dy = build_displacement(source.shape[:2], operations)
    if not np.any(dx) and not np.any(dy):
        return source.copy()

    height, width = mask.shape
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    # Inverse mapping for cv2.remap; border replication avoids dark seams.
    map_x = xx - dx
    map_y = yy - dy
    warped = cv2.remap(
        source, map_x, map_y, interpolation=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    if not lock_background:
        return warped
    alpha = np.clip(mask.astype(np.float32) / 255.0, 0.0, 1.0)
    moved_mask = cv2.remap(
        alpha, map_x, map_y, interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )
    # Pixels occupied by the original silhouette but vacated by the warped
    # silhouette need a background plate; otherwise the old body position
    # remains visible as a ghost. OpenCV inpainting is the lightweight MVP
    # fallback until a licensed LaMa model is integrated.
    vacated = np.uint8((alpha > 0.20) & (moved_mask < 0.15)) * 255
    if np.any(vacated) and source.dtype == np.uint8:
        inpaint_radius = max(2.0, min(7.0, min(width, height) * 0.006))
        background = cv2.inpaint(source, vacated, inpaint_radius, cv2.INPAINT_TELEA)
    else:
        background = source
    alpha = moved_mask
    feather_px = max(0.0, float(feather) * min(width, height))
    if feather_px > 0:
        blur = max(0.1, feather_px / 2.0)
        alpha = cv2.GaussianBlur(alpha, (0, 0), blur)
    alpha = np.clip(alpha[..., None], 0.0, 1.0)
    result = background.astype(np.float32) * (1.0 - alpha) + warped.astype(np.float32) * alpha
    if np.issubdtype(source.dtype, np.integer):
        limits = np.iinfo(source.dtype)
        result = np.clip(np.rint(result), limits.min, limits.max)
    return result.astype(source.dtype)


__all__ = ["apply_body_warp", "build_displacement"]
