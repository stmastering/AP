from __future__ import annotations

import numpy as np
import pytest

from humanpro.tone_engine import (
    apply_tone_curves,
    apply_white_balance,
    monotone_curve_lut,
)


def test_identity_curve_is_identity():
    np.testing.assert_array_equal(monotone_curve_lut([(0, 0), (1, 1)]), np.arange(256, dtype=np.uint8))


def test_monotone_curve_never_reverses_or_overshoots():
    lut = monotone_curve_lut([(0, 0), (.2, .65), (.55, .4), (1, 1)])
    assert np.all(np.diff(lut.astype(int)) >= 0)
    assert lut.min() >= 0 and lut.max() <= 255


def test_channel_curve_only_changes_target_channel():
    image = np.full((2, 2, 3), 100, dtype=np.uint8)
    result = apply_tone_curves(image, {"red": [(0, 0), (1, .5)]})
    assert np.all(result[..., 0] == 100)
    assert np.all(result[..., 1] == 100)
    assert np.all(result[..., 2] < 100)


def test_identity_white_balance_preserves_image():
    image = np.array([[[0, 30, 255], [128, 128, 128]]], dtype=np.uint8)
    np.testing.assert_array_equal(apply_white_balance(image), image)


@pytest.mark.parametrize("temperature", [-100, 0, 100])
def test_white_balance_keeps_valid_uint8(temperature):
    image = np.full((4, 4, 3), 128, dtype=np.uint8)
    result = apply_white_balance(image, temperature)
    assert result.dtype == np.uint8 and result.shape == image.shape
    assert result.min() >= 0 and result.max() <= 255


def test_auto_white_balance_neutralises_warm_midtones():
    from humanpro.tone_engine import estimate_auto_temperature

    image = np.full((40, 40, 3), (90, 110, 150), dtype=np.uint8)
    value = estimate_auto_temperature(image)
    assert value < 0
    corrected = apply_white_balance(image, value)
    assert corrected[..., 2].mean() < image[..., 2].mean()
    assert corrected[..., 0].mean() > image[..., 0].mean()


def test_auto_white_balance_returns_neutral_for_gray():
    from humanpro.tone_engine import estimate_auto_temperature

    image = np.full((40, 40, 3), 128, dtype=np.uint8)
    assert estimate_auto_temperature(image) == 0



def test_face_white_balance_leaves_background_unchanged():
    from humanpro.tone_engine import apply_face_white_balance

    image = np.full((20, 20, 3), (90, 110, 150), dtype=np.uint8)
    mask = np.zeros((20, 20), dtype=np.uint8)
    mask[5:15, 5:15] = 255
    result = apply_face_white_balance(image, -80, mask)
    np.testing.assert_array_equal(result[:5], image[:5])
    assert np.any(result[5:15, 5:15] != image[5:15, 5:15])


def test_face_white_balance_zero_strength_is_identity():
    from humanpro.tone_engine import apply_face_white_balance

    image = np.full((12, 12, 3), 120, dtype=np.uint8)
    mask = np.full((12, 12), 255, dtype=np.uint8)
    np.testing.assert_array_equal(apply_face_white_balance(image, 80, mask, 0), image)


def test_tint_zero_preserves_image():
    image = np.array([[[12, 80, 190], [128, 128, 128]]], dtype=np.uint8)
    np.testing.assert_array_equal(apply_white_balance(image, 0, 0), image)


def test_tint_adjustment_changes_green_channel_balance():
    image = np.full((8, 8, 3), 128, dtype=np.uint8)
    magenta = apply_white_balance(image, 0, 100)
    green = apply_white_balance(image, 0, -100)
    assert np.all(magenta[..., 1] < image[..., 1])
    assert np.all(green[..., 1] > image[..., 1])
