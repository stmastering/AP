from __future__ import annotations

import hashlib
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np


CACHE_VERSION = 1
CACHE_FOLDER = ".ap_session_cache"


def _application_directory() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[2]


class SessionPreviewCache:
    """Temporary on-disk cache for face masks and completed AI preview results."""

    def __init__(self) -> None:
        self.root = _application_directory() / CACHE_FOLDER
        # Any previous contents are stale: this cache is deliberately session-only.
        try:
            shutil.rmtree(self.root, ignore_errors=True)
            self.root.mkdir(parents=True, exist_ok=True)
            self.enabled = True
        except OSError:
            # Portable installs may be read-only; the in-memory cache still works.
            self.enabled = False

    @staticmethod
    def _filename(key: str) -> str:
        return hashlib.sha256(key.encode("utf-8")).hexdigest() + ".npz"

    def load(self, key: str):
        if not self.enabled:
            return None
        path = self.root / self._filename(key)
        if not path.is_file():
            return None
        try:
            with np.load(path, allow_pickle=False) as data:
                if int(data["version"][0]) != CACHE_VERSION:
                    return None
                if str(data["key"][0]) != key:
                    return None
                mask = np.ascontiguousarray(data["mask"])
                ai = np.ascontiguousarray(data["ai"]) if data["has_ai"][0] else None
                boxes = np.asarray(data["boxes"], dtype=np.float32).reshape(-1, 4)
                if mask.dtype != np.uint8 or mask.ndim != 2:
                    return None
                if ai is not None and (ai.dtype != np.uint8 or ai.ndim != 3 or ai.shape[:2] != mask.shape or ai.shape[2] != 3):
                    return None
                return mask, ai, [tuple(map(float, box)) for box in boxes]
        except (OSError, ValueError, KeyError, EOFError):
            path.unlink(missing_ok=True)
            return None

    def save(self, key: str, mask: np.ndarray, ai: np.ndarray | None, boxes) -> None:
        if not self.enabled:
            return
        target = self.root / self._filename(key)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb", suffix=".npz", prefix=".writing-", dir=self.root,
                delete=False,
            ) as stream:
                temporary = Path(stream.name)
                np.savez_compressed(
                    stream,
                    version=np.asarray([CACHE_VERSION], dtype=np.int16),
                    key=np.asarray([key]),
                    mask=np.asarray(mask, dtype=np.uint8),
                    ai=np.asarray(ai if ai is not None else np.empty((0, 0, 3), dtype=np.uint8)),
                    has_ai=np.asarray([ai is not None], dtype=np.bool_),
                    boxes=np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
                )
            temporary.replace(target)
        except (OSError, ValueError):
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def close(self) -> None:
        if self.enabled:
            shutil.rmtree(self.root, ignore_errors=True)
            self.enabled = False
