from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from humanpro.model_manager import ASSETS, _is_valid, asset_path, download_asset, sha256_file


def test_asset_paths_are_per_user_and_hashes_are_configured(tmp_path: Path) -> None:
    assert len(ASSETS["face_landmarker"]["sha256"]) == 64
    assert len(ASSETS["face_parsing"]["sha256"]) == 64
    assert len(ASSETS["abpn_smooth"]["sha256"]) == 64
    assert len(ASSETS["abpn_blemish"]["sha256"]) == 64
    assert ASSETS["abpn_smooth"]["filename"].endswith(".tflite")
    assert ASSETS["abpn_blemish"]["filename"].endswith(".tflite")
    assert asset_path("face_parsing", tmp_path) == tmp_path / "resnet18_v2.onnx"
    assert asset_path("abpn_smooth", tmp_path) == tmp_path / "skin-smooth-512-gpu.tflite"
    assert asset_path("abpn_blemish", tmp_path) == tmp_path / "skin-blemish-768-gpu.tflite"


def test_unknown_asset_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unknown model asset"):
        asset_path("not-a-model", tmp_path)


def test_invalid_or_partial_model_is_not_accepted(tmp_path: Path) -> None:
    path = tmp_path / "face_landmarker.task"
    path.write_bytes(b"PK" + b"not-the-pinned-model")
    assert not _is_valid(path, ASSETS["face_landmarker"])


def test_sha256_streaming_hash(tmp_path: Path) -> None:
    path = tmp_path / "sample.bin"
    payload = b"HumanPro model cache test" * 100
    path.write_bytes(payload)
    assert sha256_file(path) == hashlib.sha256(payload).hexdigest()


def test_task_zip_signature_with_two_byte_prefix(tmp_path: Path) -> None:
    data = bytes.fromhex("0000504b03046d6f64656c")
    path = tmp_path / "face_landmarker.task"
    path.write_bytes(data)
    asset = {
        "max_bytes": len(data) + 1,
        "signature": b"PK",
        "sha256": hashlib.sha256(data).hexdigest(),
    }
    assert _is_valid(path, asset)


def test_tflite_flatbuffer_signature_after_root_offset(tmp_path: Path) -> None:
    data = bytes.fromhex("1c00000054464c336d6f64656c")
    path = tmp_path / "segmenter.tflite"
    path.write_bytes(data)
    asset = {
        "max_bytes": len(data) + 1,
        "signature": b"TFL3",
        "sha256": hashlib.sha256(data).hexdigest(),
    }
    assert _is_valid(path, asset)


def test_rejects_signature_outside_header_window(tmp_path: Path) -> None:
    data = b"123456789PKmodel"
    path = tmp_path / "invalid.task"
    path.write_bytes(data)
    asset = {
        "max_bytes": len(data) + 1,
        "signature": b"PK",
        "sha256": hashlib.sha256(data).hexdigest(),
    }
    assert not _is_valid(path, asset)






def test_missing_model_attempts_download_and_cleans_partial_file(tmp_path: Path, monkeypatch) -> None:
    import urllib.error

    def unavailable(*args, **kwargs):
        raise urllib.error.URLError("offline")

    monkeypatch.setattr("humanpro.model_manager.urllib.request.urlopen", unavailable)
    with pytest.raises(urllib.error.URLError):
        download_asset("face_landmarker", tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_explicit_model_directory_is_used_without_fallback(tmp_path: Path, monkeypatch) -> None:
    import urllib.error

    expected = tmp_path / "face_landmarker.task"
    assert asset_path("face_landmarker", tmp_path) == expected

    def unavailable(*args, **kwargs):
        raise urllib.error.URLError("offline")

    monkeypatch.setattr("humanpro.model_manager.urllib.request.urlopen", unavailable)
    with pytest.raises(urllib.error.URLError):
        download_asset("face_landmarker", tmp_path)
    assert list(tmp_path.iterdir()) == []
