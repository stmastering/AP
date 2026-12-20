import numpy as np
import pytest

from humanpro.tone_engine import apply_tone_adjustments, estimate_auto_tone


def _image(value: int = 128) -> np.ndarray:
    return np.full((48, 64, 3), value, dtype=np.uint8)


def test_tone_adjustments_identity_returns_equal_image() -> None:
    image = _image()
    result = apply_tone_adjustments(image)
    assert np.array_equal(result, image)


@pytest.mark.parametrize("value", [-100, -1, 0, 1, 100, 255])
def test_tone_adjustments_preserve_uint8_bgr_shape(value: int) -> None:
    image = _image(value)
    result = apply_tone_adjustments(
        image, exposure=12, highlights=-25, shadows=35, contrast=18
    )
    assert result.shape == image.shape
    assert result.dtype == np.uint8
    assert np.isfinite(result).all()


def test_positive_exposure_brightens_midtones() -> None:
    image = _image(100)
    result = apply_tone_adjustments(image, exposure=10)
    assert float(result.mean()) > float(image.mean())


def test_positive_shadows_lifts_dark_image() -> None:
    image = _image(35)
    result = apply_tone_adjustments(image, shadows=60)
    assert float(result.mean()) > float(image.mean())


def test_negative_highlights_reduces_bright_values() -> None:
    image = _image(225)
    result = apply_tone_adjustments(image, highlights=-60)
    assert float(result.mean()) < float(image.mean())


def test_auto_tone_is_deterministic_and_bounded() -> None:
    image = np.tile(np.arange(64, dtype=np.uint8)[None, :, None], (48, 1, 3))
    first = estimate_auto_tone(image)
    second = estimate_auto_tone(image)
    assert first == second
    exposure, highlights, shadows, contrast = first
    assert -15 <= exposure <= 15
    assert -45 <= highlights <= 0
    assert 0 <= shadows <= 45
    assert -15 <= contrast <= 15


def test_tone_adjustments_reject_invalid_image() -> None:
    with pytest.raises(ValueError):
        apply_tone_adjustments(np.zeros((10, 10), dtype=np.uint8))
