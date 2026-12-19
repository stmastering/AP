import numpy as np
import pytest

from humanpro.compute_backend import detect_compute_backend, resize_bgr


def test_cpu_backend_is_available():
    backend = detect_compute_backend("cpu")
    assert backend.name == "cpu"
    assert backend.device == "CPU"
    assert backend.accelerated is False


def test_unknown_backend_preference_is_rejected():
    with pytest.raises(ValueError):
        detect_compute_backend("quantum")


def test_resize_preserves_shape_and_dtype():
    resized = resize_bgr(np.zeros((40, 60, 3), np.uint8), (30, 20), preference="cpu")
    assert resized.shape == (20, 30, 3)
    assert resized.dtype == np.uint8


def test_gpu_preference_has_safe_fallback():
    assert detect_compute_backend("gpu").name in {"opencv-cuda", "cpu-fallback"}
