import numpy as np
import pytest

from humanpro.image_ops import soften_image


def test_zero_strength_is_identity_copy():
    image = np.full((32, 32, 3), 127, dtype=np.uint8)
    result = soften_image(image, 0)
    assert np.array_equal(result, image)
    assert result is not image


def test_strength_returns_valid_image():
    image = np.random.default_rng(4).integers(0, 256, (48, 64, 3), dtype=np.uint8)
    result = soften_image(image, 50)
    assert result.shape == image.shape
    assert result.dtype == np.uint8
    assert result.flags.c_contiguous


def test_tiled_processing_matches_single_tile_result():
    image = np.random.default_rng(12).integers(0, 256, (180, 210, 3), dtype=np.uint8)
    tiled = soften_image(image, 35, tile_size=64)
    reference = soften_image(image, 35, tile_size=512)
    assert np.max(np.abs(tiled.astype(np.int16) - reference.astype(np.int16))) <= 1


def test_progress_reports_all_tiles():
    image = np.zeros((130, 140, 3), dtype=np.uint8)
    updates = []
    soften_image(image, 20, tile_size=64, progress=lambda done, total: updates.append((done, total)))
    assert updates[-1] == (9, 9)


def test_rejects_invalid_image():
    with pytest.raises(ValueError):
        soften_image(np.zeros((10, 10), dtype=np.uint8), 50)


def test_rejects_too_small_tiles():
    with pytest.raises(ValueError):
        soften_image(np.zeros((10, 10, 3), dtype=np.uint8), 50, tile_size=32)


def test_zero_mask_preserves_original_exactly():
    image = np.random.default_rng(21).integers(0, 256, (96, 112, 3), dtype=np.uint8)
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    result = soften_image(image, 75, mask=mask)
    assert np.array_equal(result, image)


def test_full_mask_matches_unmasked_softening():
    image = np.random.default_rng(22).integers(0, 256, (96, 112, 3), dtype=np.uint8)
    mask = np.full(image.shape[:2], 255, dtype=np.uint8)
    masked = soften_image(image, 45, mask=mask)
    baseline = soften_image(image, 45)
    assert np.max(np.abs(masked.astype(np.int16) - baseline.astype(np.int16))) <= 1


def test_mask_shape_is_validated():
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        soften_image(image, 40, mask=np.zeros((16, 16), dtype=np.uint8))


def test_preview_and_export_masked_blending_are_pixel_identical():
    from humanpro.image_ops import blend_masked_preview, blend_masked_tiled

    original = np.random.default_rng(101).integers(
        0, 256, (137, 151, 3), dtype=np.uint8
    )
    generated = np.random.default_rng(102).integers(
        0, 256, original.shape, dtype=np.uint8
    )
    mask = np.random.default_rng(103).integers(
        0, 256, original.shape[:2], dtype=np.uint8
    )

    preview = blend_masked_preview(original, generated, mask, 67)
    export = blend_masked_tiled(original, generated, mask, 67, tile_size=64)

    assert np.array_equal(preview, export)


def test_blend_masked_preview_leaves_background_unchanged():
    import numpy as np

    from humanpro.image_ops import blend_masked_preview

    original = np.full((8, 8, 3), 20, dtype=np.uint8)
    smoothed = np.full((8, 8, 3), 220, dtype=np.uint8)
    mask = np.zeros((8, 8), dtype=np.uint8)
    mask[:, :4] = 255

    result = blend_masked_preview(original, smoothed, mask, 100)

    assert np.all(result[:, 4:] == original[:, 4:])
    assert np.all(result[:, :4] > original[:, :4])


def test_blend_masked_preview_strength_zero_is_identity():
    import numpy as np

    from humanpro.image_ops import blend_masked_preview

    original = np.arange(8 * 8 * 3, dtype=np.uint8).reshape(8, 8, 3)
    smoothed = np.flip(original, axis=1).copy()
    mask = np.full((8, 8), 255, dtype=np.uint8)

    result = blend_masked_preview(original, smoothed, mask, 0)

    assert np.array_equal(result, original)


def test_preview_strength_is_applied_once_to_full_filtered_image():
    from humanpro.image_ops import blend_masked_preview

    image = np.random.default_rng(42).integers(
        0, 256, (96, 96, 3), dtype=np.uint8
    )
    filtered = soften_image(image, 100)
    mask = np.full(image.shape[:2], 255, dtype=np.uint8)
    half = blend_masked_preview(image, filtered, mask, 50)
    full = blend_masked_preview(image, filtered, mask, 100)

    assert np.any(filtered != image)
    assert np.mean(np.abs(full.astype(np.int16) - image.astype(np.int16))) > np.mean(
        np.abs(half.astype(np.int16) - image.astype(np.int16))
    )


def test_overlay_mask_film_keeps_unmasked_pixels_unchanged():
    from humanpro.image_ops import overlay_mask_film

    image = np.full((12, 16, 3), 80, dtype=np.uint8)
    mask = np.zeros((12, 16), dtype=np.uint8)
    mask[:, :8] = 255
    result = overlay_mask_film(image, mask)

    assert np.array_equal(result[:, 8:], image[:, 8:])
    assert np.any(result[:, :8] != image[:, :8])


def test_overlay_mask_film_respects_soft_edges_and_zero_opacity():
    from humanpro.image_ops import overlay_mask_film

    image = np.full((8, 8, 3), 100, dtype=np.uint8)
    mask = np.zeros((8, 8), dtype=np.uint8)
    mask[2:6, 2:6] = 128
    soft = overlay_mask_film(image, mask, opacity=0.5)
    zero = overlay_mask_film(image, mask, opacity=0.0)

    assert np.array_equal(zero, image)
    assert np.all(soft[2:6, 2:6] != image[2:6, 2:6])
    assert np.array_equal(soft[0, 0], image[0, 0])


def test_overlay_mask_film_validates_mask_shape():
    from humanpro.image_ops import overlay_mask_film

    image = np.zeros((8, 8, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        overlay_mask_film(image, np.zeros((4, 4), dtype=np.uint8))


def test_tiled_retouch_matches_full_frame_reference():
    from humanpro.image_ops import blend_masked_preview, retouch_image_tiled

    image = np.random.default_rng(77).integers(0, 256, (180, 210, 3), dtype=np.uint8)
    mask = np.random.default_rng(78).integers(0, 256, image.shape[:2], dtype=np.uint8)
    expected = blend_masked_preview(image, soften_image(image, 100), mask, 63)
    actual = retouch_image_tiled(image, mask, 63, tile_size=64)
    assert np.max(np.abs(actual.astype(np.int16) - expected.astype(np.int16))) <= 1


def test_tiled_retouch_zero_strength_is_identity():
    from humanpro.image_ops import retouch_image_tiled

    image = np.random.default_rng(79).integers(0, 256, (40, 50, 3), dtype=np.uint8)
    mask = np.full(image.shape[:2], 255, dtype=np.uint8)
    assert np.array_equal(retouch_image_tiled(image, mask, 0), image)


def test_preview_strength_matches_export_intensity_without_dampening():
    from humanpro.image_ops import blend_masked_preview

    original = np.full((4, 4, 3), 20, dtype=np.uint8)
    retouched = np.full((4, 4, 3), 220, dtype=np.uint8)
    mask = np.full((4, 4), 255, dtype=np.uint8)

    result = blend_masked_preview(original, retouched, mask, 70)

    assert np.all(result == 171)
