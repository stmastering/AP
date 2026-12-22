from __future__ import annotations

import numpy as np
import pytest

from humanpro.lut_engine import _load_cube, apply_lut, import_lut


def write_identity(path):
    lines = ['TITLE "identity"', 'LUT_3D_SIZE 2']
    for b in range(2):
        for g in range(2):
            for r in range(2):
                lines.append(f'{r} {g} {b}')
    path.write_text('\n'.join(lines), encoding='utf-8')


def test_identity_lut_preserves_pixels(tmp_path, monkeypatch):
    import humanpro.lut_engine as engine
    source = tmp_path / 'identity.cube'
    write_identity(source)
    monkeypatch.setattr(engine, '_lut_paths', lambda: [source])
    image = np.array([[[0, 64, 255], [13, 128, 240]]], dtype=np.uint8)
    np.testing.assert_array_equal(apply_lut(image, 'identity'), image)


def test_import_lut_validates_and_copies(tmp_path, monkeypatch):
    import humanpro.lut_engine as engine
    source = tmp_path / 'my-look.cube'
    write_identity(source)
    target = tmp_path / 'user-luts'
    monkeypatch.setattr(engine, '_application_lut_root', lambda: target)
    assert import_lut(source) == 'my-look'
    assert (target / 'my-look.cube').is_file()
    assert engine._application_lut_root() == target


def test_rejects_incomplete_lut(tmp_path):
    path = tmp_path / 'broken.cube'
    path.write_text('LUT_3D_SIZE 2\n0 0 0\n', encoding='utf-8')
    with pytest.raises(ValueError):
        _load_cube(str(path))


def test_rejects_1d_lut(tmp_path):
    path = tmp_path / 'one-d.cube'
    path.write_text('LUT_1D_SIZE 2\n0 0 0\n1 1 1\n', encoding='utf-8')
    with pytest.raises(ValueError, match='1D LUTs'):
        _load_cube(str(path))


def test_rgb_channels_are_applied_in_cube_order(tmp_path, monkeypatch):
    import humanpro.lut_engine as engine
    source = tmp_path / "red-invert.cube"
    lines = ["LUT_3D_SIZE 2"]
    for b in range(2):
        for g in range(2):
            for r in range(2):
                lines.append(f"{1-r} {g} {b}")
    source.write_text("\n".join(lines), encoding="utf-8")
    monkeypatch.setattr(engine, "_lut_paths", lambda: [source])
    image = np.array([[[0, 0, 255], [255, 0, 0]]], dtype=np.uint8)
    result = apply_lut(image, "red-invert")
    expected = np.array([[[0, 0, 0], [255, 0, 255]]], dtype=np.uint8)
    np.testing.assert_array_equal(result, expected)



def test_lut_strength_zero_preserves_original_and_full_applies_lut(tmp_path, monkeypatch):
    import humanpro.lut_engine as engine

    source = tmp_path / "red-invert.cube"
    lines = ["LUT_3D_SIZE 2"]
    for b in range(2):
        for g in range(2):
            for r in range(2):
                lines.append(f"{1-r} {g} {b}")
    source.write_text("\n".join(lines), encoding="utf-8")
    monkeypatch.setattr(engine, "_lut_paths", lambda: [source])
    image = np.array([[[0, 0, 255]]], dtype=np.uint8)

    np.testing.assert_array_equal(apply_lut(image, "red-invert", 0), image)
    np.testing.assert_array_equal(
        apply_lut(image, "red-invert", 100),
        np.array([[[0, 0, 0]]], dtype=np.uint8),
    )
