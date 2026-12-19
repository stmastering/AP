import numpy as np
import pytest

from humanpro.body_warp import apply_body_warp, build_displacement


def test_empty_operations_are_identity():
    image = np.zeros((64, 48, 3), np.uint8)
    mask = np.full((64, 48), 255, np.uint8)
    result = apply_body_warp(image, mask, [])
    assert np.array_equal(result, image)


def test_push_creates_finite_local_displacement():
    dx, dy = build_displacement((100, 80), [{
        "type": "push", "center": [0.5, 0.5], "radius": 0.3,
        "strength": 0.2, "direction": [1, 0],
    }])
    assert np.isfinite(dx).all() and np.isfinite(dy).all()
    assert dx[50, 40] > 0
    assert np.max(np.abs(dx)) <= 35


def test_locked_background_is_unchanged_outside_subject():
    image = np.zeros((80, 80, 3), np.uint8)
    image[:, :, 0] = np.arange(80, dtype=np.uint8)[None, :]
    mask = np.zeros((80, 80), np.uint8)
    mask[15:65, 25:55] = 255
    result = apply_body_warp(image, mask, [{
        "type": "slim", "center": [0.5, 0.5], "radius_x": 0.25,
        "radius_y": 0.4, "strength": 0.3,
    }], lock_background=True, feather=0)
    # Pixels well away from the moved subject stay byte-identical.
    outside = np.ones(mask.shape, dtype=bool)
    outside[5:75, 5:75] = False
    assert np.array_equal(result[outside], image[outside])


def test_rejects_bad_mask_and_unknown_operation():
    image = np.zeros((20, 20, 3), np.uint8)
    with pytest.raises(ValueError):
        apply_body_warp(image, np.zeros((10, 10), np.uint8), [])
    with pytest.raises(ValueError):
        build_displacement((20, 20), [{"type": "magic"}])


def test_locked_background_fills_vacated_subject_pixels():
    image = np.full((80, 80, 3), 20, np.uint8)
    image[15:65, 25:55] = 220
    mask = np.zeros((80, 80), np.uint8)
    mask[15:65, 25:55] = 255
    result = apply_body_warp(image, mask, [{
        "type": "slim", "center": [0.5, 0.5], "radius_x": 0.25,
        "radius_y": 0.4, "strength": 0.5,
    }], lock_background=True, feather=0)
    # The old left contour is vacated; it must reveal a reconstructed plate,
    # not the original bright subject pixels.
    assert int(result[40, 26, 0]) < 100


def test_width_frame_changes_only_horizontal_displacement():
    frame = [0.30, 0.12, 0.70, 0.92]
    expand_x, expand_y = build_displacement((100, 100), [{
        "type": "width", "frame": frame, "strength": 0.25,
    }])
    narrow_x, narrow_y = build_displacement((100, 100), [{
        "type": "width", "frame": frame, "strength": -0.25,
    }])
    assert expand_x[50, 65] > 0
    assert narrow_x[50, 65] < 0
    assert np.count_nonzero(expand_y) == 0
    assert np.count_nonzero(narrow_y) == 0


def test_push_with_frame_uses_frame_scale_without_undefined_radius():
    dx, dy = build_displacement((100, 100), [{
        "type": "push", "frame": [0.30, 0.12, 0.70, 0.92],
        "strength": 0.2, "direction": [1, 0],
    }])
    assert np.isfinite(dx).all() and np.isfinite(dy).all()
    assert dx[50, 50] > 0
    assert np.count_nonzero(dy) == 0
