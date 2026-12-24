import numpy as np
import pytest

from humanpro.effects_engine import apply_tone_curves, denoise_image, sharpen_image


@pytest.fixture
def image() -> np.ndarray:
    rng = np.random.default_rng(42)
    base = np.full((48, 64, 3), 128, dtype=np.uint8)
    base[12:36, 16:48] = 180
    noise = rng.normal(0, 9, base.shape).astype(np.int16)
    return np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def test_denoise_zero_is_non_destructive_noop(image: np.ndarray) -> None:
    result = denoise_image(image, 0, 0)
    assert np.array_equal(result, image)
    assert result is not image


def test_denoise_changes_noisy_image(image: np.ndarray) -> None:
    result = denoise_image(image, 35, 25)
    assert result.shape == image.shape
    assert result.dtype == np.uint8
    assert not np.array_equal(result, image)


def test_sharpen_zero_is_noop_and_strength_changes_edges(image: np.ndarray) -> None:
    assert np.array_equal(sharpen_image(image, 0), image)
    result = sharpen_image(image, 60)
    assert result.shape == image.shape
    assert result.dtype == np.uint8
    assert not np.array_equal(result, image)


def test_identity_curves_preserve_pixels(image: np.ndarray) -> None:
    result = apply_tone_curves(image)
    assert np.array_equal(result, image)


def test_master_curve_changes_tone(image: np.ndarray) -> None:
    result = apply_tone_curves(image, master=((0, 0), (128, 150), (255, 255)))
    assert result.shape == image.shape
    assert result.dtype == np.uint8
    assert not np.array_equal(result, image)


@pytest.mark.parametrize(
    "points",
    [
        ((0, 0),),
        ((0, 0), (255, 255), (128, 128)),
        ((1, 0), (255, 255)),
        ((0, 0), (254, 255)),
        ((0, 0), (256, 255)),
    ],
)
def test_invalid_curve_points_are_rejected(image: np.ndarray, points: tuple) -> None:
    with pytest.raises(ValueError):
        apply_tone_curves(image, master=points)


@pytest.mark.parametrize("value", [-1, 101, True, 1.5])
def test_invalid_denoise_strength_is_rejected(image: np.ndarray, value: int) -> None:
    with pytest.raises(ValueError):
        denoise_image(image, value, 0)


@pytest.mark.parametrize("value", [-1, 101, True, 1.5])
def test_invalid_sharpen_strength_is_rejected(image: np.ndarray, value: int) -> None:
    with pytest.raises(ValueError):
        sharpen_image(image, value)
