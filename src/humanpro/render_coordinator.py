from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from threading import RLock

import numpy as np

from humanpro.render_contract import RenderRequest


@dataclass(frozen=True, slots=True)
class CachedRender:
    image: np.ndarray
    size_bytes: int


class RenderCoordinator:
    """Coordinates preview generations and a bounded cache of rendered frames.

    All public methods are safe to call from the GUI thread or worker callbacks.
    A stale request can never replace the current document generation or publish
    a result, while cache entries remain reusable across generations.
    """

    def __init__(self, *, max_cache_bytes: int = 512 * 1024 * 1024) -> None:
        if isinstance(max_cache_bytes, bool) or not isinstance(max_cache_bytes, int):
            raise TypeError("max_cache_bytes must be an integer")
        if max_cache_bytes < 0:
            raise ValueError("max_cache_bytes must not be negative")
        self.max_cache_bytes = max_cache_bytes
        self._generations: dict[str, int] = {}
        self._cache: OrderedDict[str, CachedRender] = OrderedDict()
        self._cache_bytes = 0
        self._lock = RLock()

    def begin(self, request: RenderRequest) -> bool:
        """Register only a strictly newer generation for this document."""
        with self._lock:
            current = self._generations.get(request.document_id, -1)
            if request.generation <= current:
                return False
            self._generations[request.document_id] = request.generation
            return True

    def is_current(self, request: RenderRequest) -> bool:
        with self._lock:
            return self._generations.get(request.document_id) == request.generation

    def cached(self, request: RenderRequest) -> np.ndarray | None:
        """Return a cached frame, promoting it to most-recently-used."""
        with self._lock:
            entry = self._cache.get(request.cache_key)
            if entry is None:
                return None
            self._cache.move_to_end(request.cache_key)
            return entry.image

    def publish(self, request: RenderRequest, image: np.ndarray) -> bool:
        """Cache and accept a completed frame only if its request is still current."""
        if not isinstance(image, np.ndarray) or image.ndim not in (2, 3):
            raise ValueError("rendered image must be a 2D or 3D numpy array")
        if image.size == 0:
            raise ValueError("rendered image must not be empty")
        expected_shape = (request.output_size[1], request.output_size[0])
        if image.shape[:2] != expected_shape:
            raise ValueError(
                "rendered image dimensions must match request output_size "
                f"(expected {expected_shape[1]}x{expected_shape[0]}, "
                f"got {image.shape[1]}x{image.shape[0]})"
            )
        with self._lock:
            if self._generations.get(request.document_id) != request.generation:
                return False
            key = request.cache_key
            previous = self._cache.pop(key, None)
            if previous is not None:
                self._cache_bytes -= previous.size_bytes
            if image.nbytes <= self.max_cache_bytes:
                # The cache owns an immutable snapshot. Workers and UI consumers
                # may still hold the original array, so never retain that buffer.
                # A read-only flag on an owning ndarray can be reversed by
                # callers with setflags(write=True). Back the cached view with
                # immutable bytes so even that escape hatch cannot mutate it.
                buffer = image.tobytes(order="C")
                snapshot = np.frombuffer(buffer, dtype=image.dtype).reshape(image.shape)
                self._cache[key] = CachedRender(snapshot, int(snapshot.nbytes))
                self._cache_bytes += int(snapshot.nbytes)
                while self._cache_bytes > self.max_cache_bytes and self._cache:
                    _, evicted = self._cache.popitem(last=False)
                    self._cache_bytes -= evicted.size_bytes
            return True

    def invalidate(self, document_id: str) -> int:
        """Advance a document generation, invalidating all in-flight results."""
        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError("document_id must be a non-empty string")
        with self._lock:
            generation = self._generations.get(document_id, -1) + 1
            self._generations[document_id] = generation
            return generation

    def clear_cache(self) -> None:
        with self._lock:
            self._cache.clear()
            self._cache_bytes = 0

    @property
    def cache_bytes(self) -> int:
        with self._lock:
            return self._cache_bytes
