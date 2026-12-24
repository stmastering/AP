from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np


def soften_image(
    image: np.ndarray,
    strength: int,
    *,
    tile_size: int = 1024,
    progress: Callable[[int, int], None] | None = None,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Apply a globally aligned multiscale filter and render its output in tiles.

    The pyramid is built once in document coordinates. Tiles never downsample
    independently: they only upsample globally aligned base pixels, restore fine
    detail and blend the result. Thus tile_size cannot alter the sampling grid.
    """
    if image is None or image.size == 0:
        raise ValueError("image must be a non-empty array")
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be an uint8 BGR image")
    if tile_size < 64:
        raise ValueError("tile_size must be at least 64")
    if mask is not None and (mask.shape != image.shape[:2] or mask.dtype != np.uint8):
        raise ValueError("mask must be a uint8 array matching image height and width")

    amount = int(np.clip(strength, 0, 100))
    if amount == 0 or (mask is not None and not np.any(mask)):
        if progress:
            progress(1, 1)
        return image.copy()

    height, width = image.shape[:2]
    columns = (width + tile_size - 1) // tile_size
    rows = (height + tile_size - 1) // tile_size
    total = rows * columns

    # Global half/quarter pyramid: one sampling grid for the whole document.
    half_size = (max(1, width // 2), max(1, height // 2))
    quarter_size = (max(1, half_size[0] // 2), max(1, half_size[1] // 2))
    half = cv2.resize(image, half_size, interpolation=cv2.INTER_AREA)
    quarter = cv2.resize(half, quarter_size, interpolation=cv2.INTER_AREA)
    sigma_color = 22.0 + amount * 0.30
    qbase = cv2.bilateralFilter(quarter, 0, sigma_color, 6.0 + amount * 0.04)
    hbase = cv2.bilateralFilter(half, 0, sigma_color * 0.72, 4.5 + amount * 0.03)
    q_up = cv2.resize(qbase, half_size, interpolation=cv2.INTER_CUBIC)

    # Signed 16-bit detail avoids several full-sized float32 intermediates.
    half_signed = half.astype(np.int16)
    half_blur = cv2.GaussianBlur(half_signed, (0, 0), 1.15)
    h_detail = cv2.subtract(half_signed, half_blur)
    base_mix = cv2.addWeighted(hbase, 0.68, q_up, 0.32, 0, dtype=cv2.CV_16S)
    h_mix = cv2.addWeighted(base_mix, 1.0, h_detail, 0.55, 0, dtype=cv2.CV_32F)
    half_base = np.clip(h_mix, 0, 255).astype(np.uint8)
    del half, quarter, qbase, hbase, q_up, half_signed, half_blur
    del h_detail, base_mix, h_mix

    # Upsample the same global base coordinates per output tile. remap's source
    # coordinates use OpenCV resize's pixel-centre convention and replicated
    # image-edge samples; no tile-local resize or seam-dependent filter exists.
    halo = 6
    # Reinject only restrained original micro-texture; do not sharpen edges.
    keep = 0.35 + 0.20 * (1.0 - amount / 100.0)
    result = np.empty_like(image)
    completed = 0
    base_height, base_width = half_base.shape[:2]
    for y0 in range(0, height, tile_size):
        y1 = min(y0 + tile_size, height)
        sy0, sy1 = max(0, y0 - halo), min(height, y1 + halo)
        ys = ((np.arange(y0, y1, dtype=np.float32) + 0.5)
              * (base_height / height) - 0.5)
        for x0 in range(0, width, tile_size):
            x1 = min(x0 + tile_size, width)
            sx0, sx1 = max(0, x0 - halo), min(width, x1 + halo)
            xs = ((np.arange(x0, x1, dtype=np.float32) + 0.5)
                  * (base_width / width) - 0.5)
            map_x = np.broadcast_to(xs[None, :], (y1 - y0, x1 - x0)).copy()
            map_y = np.broadcast_to(ys[:, None], (y1 - y0, x1 - x0)).copy()
            base_tile = cv2.remap(
                half_base, map_x, map_y, cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REPLICATE,
            )

            source = image[sy0:sy1, sx0:sx1].astype(np.float32)
            fine = source - cv2.GaussianBlur(source, (0, 0), 1.35)
            fine_core = fine[
                y0 - sy0:y1 - sy0, x0 - sx0:x1 - sx0
            ]
            smooth = np.clip(
                base_tile.astype(np.float32) + fine_core * keep, 0, 255
            ).astype(np.uint8)
            if mask is None:
                result[y0:y1, x0:x1] = smooth
            else:
                alpha = (
                    mask[y0:y1, x0:x1].astype(np.float32) / 255.0
                )[..., None]
                original = image[y0:y1, x0:x1].astype(np.float32)
                result[y0:y1, x0:x1] = np.clip(
                    np.rint(original * (1.0 - alpha) + smooth.astype(np.float32) * alpha),
                    0, 255,
                ).astype(np.uint8)
            completed += 1
            if progress:
                progress(completed, total)

    return np.ascontiguousarray(result)

def blend_masked_preview(
    original: np.ndarray,
    smoothed: np.ndarray,
    mask: np.ndarray,
    strength: int,
) -> np.ndarray:
    """Blend a precomputed smooth preview through a soft uint8 mask."""
    if (
        original.dtype != np.uint8
        or smoothed.dtype != np.uint8
        or original.shape != smoothed.shape
        or original.ndim != 3
        or original.shape[2] != 3
    ):
        raise ValueError("original and smoothed must be matching uint8 BGR images")
    if mask.dtype != np.uint8 or mask.shape != original.shape[:2]:
        raise ValueError("mask must be a uint8 array matching the image")
    amount = min(1.0, float(np.clip(strength, 0, 100)) / 100.0 * 1.08)
    alpha = (mask.astype(np.float32) / 255.0 * amount)[..., None]
    blended = (
        original.astype(np.float32) * (1.0 - alpha)
        + smoothed.astype(np.float32) * alpha
    )
    return np.clip(np.rint(blended), 0, 255).astype(np.uint8)


def blend_masked_tiled(
    original: np.ndarray,
    generated: np.ndarray,
    mask: np.ndarray,
    strength: int,
    *,
    tile_size: int = 1024,
) -> np.ndarray:
    """Blend a generated layer through a soft mask with bounded working memory."""
    if (
        original.dtype != np.uint8
        or generated.dtype != np.uint8
        or original.shape != generated.shape
        or original.ndim != 3
        or original.shape[2] != 3
    ):
        raise ValueError("original and generated must be matching uint8 BGR images")
    if mask.dtype != np.uint8 or mask.shape != original.shape[:2]:
        raise ValueError("mask must be a uint8 array matching the image")
    if tile_size < 64:
        raise ValueError("tile_size must be at least 64")
    amount = min(1.0, float(np.clip(strength, 0, 100)) / 100.0 * 1.08)
    if amount == 0.0 or not np.any(mask):
        return original.copy()

    height, width = original.shape[:2]
    result = np.empty_like(original)
    for y0 in range(0, height, tile_size):
        y1 = min(y0 + tile_size, height)
        for x0 in range(0, width, tile_size):
            x1 = min(x0 + tile_size, width)
            alpha = (
                mask[y0:y1, x0:x1].astype(np.float32) * (amount / 255.0)
            )[..., None]
            source_tile = original[y0:y1, x0:x1].astype(np.float32)
            generated_tile = generated[y0:y1, x0:x1].astype(np.float32)
            result[y0:y1, x0:x1] = np.clip(
                np.rint(source_tile * (1.0 - alpha) + generated_tile * alpha),
                0, 255,
            ).astype(np.uint8)
    return result


def overlay_mask_film(
    image: np.ndarray,
    mask: np.ndarray,
    *,
    color_bgr: tuple[int, int, int] = (220, 105, 55),
    opacity: float = 0.42,
) -> np.ndarray:
    """Render a soft, translucent color film over a grayscale confidence mask."""
    if image is None or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be an uint8 BGR image")
    if mask is None or mask.dtype != np.uint8 or mask.shape != image.shape[:2]:
        raise ValueError("mask must be a uint8 array matching image height and width")
    if len(color_bgr) != 3 or any(not 0 <= int(channel) <= 255 for channel in color_bgr):
        raise ValueError("color_bgr must contain three values in [0, 255]")
    amount = float(np.clip(opacity, 0.0, 1.0))
    if amount == 0.0 or not np.any(mask):
        return image.copy()
    alpha = (mask.astype(np.float32) / 255.0 * amount)[..., None]
    color = np.asarray(color_bgr, dtype=np.float32).reshape(1, 1, 3)
    blended = image.astype(np.float32) * (1.0 - alpha) + color * alpha
    return np.clip(np.rint(blended), 0, 255).astype(np.uint8)


def retouch_image_tiled(
    image: np.ndarray,
    mask: np.ndarray,
    strength: int,
    *,
    tile_size: int = 1024,
    progress: Callable[[int, int], None] | None = None,
) -> np.ndarray:
    """Apply the same global smooth pass as preview, then blend/write in tiles."""
    if image is None or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be an uint8 BGR image")
    if mask is None or mask.dtype != np.uint8 or mask.shape != image.shape[:2]:
        raise ValueError("mask must be a uint8 array matching the image")
    if tile_size < 64:
        raise ValueError("tile_size must be at least 64")

    # Keep export intensity identical to the interactive preview (which
    # applies the same 8% perceptual-strength compensation).
    amount = min(1.0, float(np.clip(strength, 0, 100)) / 100.0 * 1.08)
    if amount == 0.0 or not np.any(mask):
        if progress:
            progress(1, 1)
        return image.copy()

    # Share the exact preview filter; tile_size affects only the subsequent
    # blend/write pass, so export and preview cannot drift algorithmically.
    smooth = soften_image(image, 100, tile_size=tile_size)
    height, width = image.shape[:2]
    columns = (width + tile_size - 1) // tile_size
    rows = (height + tile_size - 1) // tile_size
    total = rows * columns
    result = np.empty_like(image)
    completed = 0
    for y0 in range(0, height, tile_size):
        y1 = min(y0 + tile_size, height)
        for x0 in range(0, width, tile_size):
            x1 = min(x0 + tile_size, width)
            alpha = (
                mask[y0:y1, x0:x1].astype(np.float32) * (amount / 255.0)
            )[..., None]
            original = image[y0:y1, x0:x1].astype(np.float32)
            filtered = smooth[y0:y1, x0:x1].astype(np.float32)
            result[y0:y1, x0:x1] = np.clip(
                np.rint(original * (1.0 - alpha) + filtered * alpha), 0, 255
            ).astype(np.uint8)
            completed += 1
            if progress:
                progress(completed, total)
    return np.ascontiguousarray(result)
