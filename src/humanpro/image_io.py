from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

RAW_SUFFIXES = frozenset({".cr2", ".cr3", ".nef", ".nrw", ".raf"})


def decode_image(path: str | Path) -> np.ndarray:
    """Decode JPEG/TIFF and camera RAW files to 8-bit BGR.

    Nikon NEF/NRW and Fujifilm RAF files prefer the embedded, in-camera
    JPEG preview so that camera Picture Controls, tone curves, and color
    rendering are preserved. Other RAW formats are developed by LibRaw.
    """
    source = Path(path)
    if source.suffix.lower() in RAW_SUFFIXES:
        try:
            import rawpy
        except ImportError as exc:
            raise RuntimeError(
                "Для открытия RAW необходим компонент rawpy (LibRaw)."
            ) from exc
        try:
            with rawpy.imread(str(source)) as raw:
                if source.suffix.lower() in {".nef", ".nrw", ".raf"}:
                    try:
                        thumbnail = raw.extract_thumb()
                    except rawpy.LibRawError:
                        thumbnail = None
                    if thumbnail is not None and thumbnail.format == rawpy.ThumbFormat.JPEG:
                        encoded = np.frombuffer(thumbnail.data, dtype=np.uint8)
                        embedded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
                        if embedded is not None:
                            return embedded
                rgb = raw.postprocess(
                    output_bps=8,
                    output_color=rawpy.ColorSpace.sRGB,
                    use_camera_wb=True,
                    no_auto_bright=True,
                )
        except Exception as exc:
            raise ValueError(f"Не удалось прочитать RAW {source.name}: {exc}") from exc
        return cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)

    try:
        encoded = np.fromfile(str(source), dtype=np.uint8)
    except OSError as exc:
        raise OSError(f"Не удалось прочитать файл {source}: {exc}") from exc
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Неподдерживаемый или повреждённый файл: {source.name}")
    return image
