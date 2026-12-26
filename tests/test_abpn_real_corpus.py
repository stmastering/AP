from __future__ import annotations

import numpy as np
import pytest

from scripts.compare_abpn_real_corpus import compare_image


class FakeMasker:
    def __init__(self, boxes):
        self.boxes = boxes

    def mask_and_boxes(self, image):
        return np.full(image.shape[:2], 255, dtype=np.uint8), self.boxes


class FakeEngine:
    def __init__(self, offset=0, shape_delta=0):
        self.offset = offset
        self.shape_delta = shape_delta

    def retouch(self, image, mask, boxes, **kwargs):
        result = np.clip(image.astype(np.int16) + self.offset, 0, 255).astype(np.uint8)
        if self.shape_delta:
            result = result[:-self.shape_delta]
        return result


def test_corpus_comparison_reports_pixel_parity_and_edge_crops():
    image = np.full((32, 32, 3), 100, dtype=np.uint8)
    result = compare_image(
        "portraits/edge.jpg",
        image,
        FakeMasker([(0.0, 0.0, 8.0, 8.0)]),
        FakeEngine(offset=1),
        FakeEngine(offset=2),
    )

    assert result["status"] == "compared"
    assert result["face_count"] == 1
    assert result["edge_clipped_faces"] == 1
    assert result["max_abs_error"] == 1
    assert result["mean_abs_error"] == 1.0
    assert result["p95_abs_error"] == 1.0
    assert result["pixels_with_any_difference"] == 32 * 32
    assert result["psnr_db"] == pytest.approx(20 * np.log10(255))


def test_corpus_comparison_marks_perfect_parity_json_safe():
    image = np.full((32, 32, 3), 100, dtype=np.uint8)
    result = compare_image(
        "same.jpg", image, FakeMasker([(10.0, 10.0, 20.0, 20.0)]),
        FakeEngine(), FakeEngine(),
    )

    assert result["max_abs_error"] == 0
    assert result["psnr_db"] is None


def test_corpus_comparison_skips_images_without_faces():
    image = np.zeros((16, 16, 3), dtype=np.uint8)
    result = compare_image(
        "empty.jpg", image, FakeMasker([]), FakeEngine(), FakeEngine()
    )

    assert result == {
        "file": "empty.jpg", "status": "no_faces", "face_count": 0
    }


def test_corpus_comparison_rejects_backend_output_shape_mismatch():
    image = np.zeros((16, 16, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="changed source image dimensions"):
        compare_image(
            "bad.jpg",
            image,
            FakeMasker([(4.0, 4.0, 12.0, 12.0)]),
            FakeEngine(),
            FakeEngine(shape_delta=1),
        )
