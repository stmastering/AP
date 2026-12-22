from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np

from humanpro.image_io import RAW_SUFFIXES, decode_image


def test_canon_and_nikon_raw_suffixes_are_supported():
    assert RAW_SUFFIXES == {".cr2", ".cr3", ".nef", ".nrw", ".raf"}


def test_raw_decode_uses_camera_white_balance_and_returns_bgr(tmp_path, monkeypatch):
    path = tmp_path / "portrait.CR2"
    path.write_bytes(b"raw")
    rgb = np.array([[[255, 0, 0], [0, 0, 255]]], dtype=np.uint8)

    class FakeRaw:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def postprocess(self, **kwargs):
            assert kwargs["output_bps"] == 8
            assert kwargs["output_color"] == "srgb"
            assert kwargs["use_camera_wb"] is True
            assert kwargs["no_auto_bright"] is True
            return rgb

    fake_rawpy = SimpleNamespace(
        ColorSpace=SimpleNamespace(sRGB="srgb"),
        imread=lambda filename: FakeRaw(),
    )
    monkeypatch.setitem(sys.modules, "rawpy", fake_rawpy)

    image = decode_image(path)

    np.testing.assert_array_equal(image, rgb[..., ::-1])


def test_fujifilm_raf_uses_embedded_jpeg_preview(tmp_path, monkeypatch):
    import cv2

    path = tmp_path / "portrait.RAF"
    path.write_bytes(b"raw")
    expected = np.array([[[12, 80, 190]]], dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", expected)
    assert ok

    class FakeRaw:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def extract_thumb(self):
            return SimpleNamespace(format="jpeg", data=encoded.tobytes())

        def postprocess(self, **kwargs):
            raise AssertionError("RAF should use its embedded JPEG preview")

    fake_rawpy = SimpleNamespace(
        ThumbFormat=SimpleNamespace(JPEG="jpeg"),
        ColorSpace=SimpleNamespace(sRGB="srgb"),
        imread=lambda filename: FakeRaw(),
    )
    monkeypatch.setitem(sys.modules, "rawpy", fake_rawpy)

    image = decode_image(path)

    assert image.shape == expected.shape
    assert np.max(np.abs(image.astype(int) - expected.astype(int))) <= 3


def test_nikon_nef_uses_embedded_jpeg_preview(tmp_path, monkeypatch):
    import cv2

    path = tmp_path / "nikon.NEF"
    path.write_bytes(b"raw")
    expected = np.array([[[18, 92, 205]]], dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", expected)
    assert ok

    class FakeRaw:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def extract_thumb(self):
            return SimpleNamespace(format="jpeg", data=encoded.tobytes())

        def postprocess(self, **kwargs):
            raise AssertionError("NEF should use its embedded camera JPEG")

    fake_rawpy = SimpleNamespace(
        ThumbFormat=SimpleNamespace(JPEG="jpeg"),
        ColorSpace=SimpleNamespace(sRGB="srgb"),
        imread=lambda filename: FakeRaw(),
    )
    monkeypatch.setitem(sys.modules, "rawpy", fake_rawpy)

    image = decode_image(path)

    assert image.shape == expected.shape
    assert np.max(np.abs(image.astype(int) - expected.astype(int))) <= 3
