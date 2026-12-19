from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path
from threading import Lock

# In a portable Windows build, models live beside AP.exe in HumanPro/models.
# The environment override is retained for tests and developer diagnostics only.
MODEL_DIR = Path(os.environ["HUMANPRO_MODEL_DIR"]) if os.environ.get("HUMANPRO_MODEL_DIR") else None
_MODEL_LOCK = Lock()

ASSETS = {
    "abpn_smooth": {
        "filename": "skin-smooth-512-gpu.tflite",
        "sha256": "c50b14b594f5136bccbf35ff11ea20c075f681ad4d088ecbc24466cdab52b043",
        "max_bytes": 100 * 1024 * 1024,
        "signature": b"TFL3",
    },
    "abpn_blemish": {
        "filename": "skin-blemish-768-gpu.tflite",
        "sha256": "8dce541ec9c75fec40e85433832b4c781b9b7d7f23dfcbc93635bd222fdccfc5",
        "max_bytes": 100 * 1024 * 1024,
        "signature": b"TFL3",
    },
    "face_landmarker": {
        "filename": "face_landmarker.task",
        "sha256": "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
        "max_bytes": 30 * 1024 * 1024,
        "signature": b"PK",
    },
    "selfie_segmentation": {
        "filename": "selfie_segmenter.tflite",
        "sha256": "191ac9529ae506ee0beefa6b2c945a172dab9d07d1e802a290a4e4038226658b",
        "max_bytes": 4 * 1024 * 1024,
        "signature": b"TFL3",
    },
    "face_parsing": {
        "filename": "resnet18_v2.onnx",
        "sha256": "e2be78c67f667d59d2ab4a21071b00954824c4c3b329dd92593afd319dd70a16",
        "max_bytes": 60 * 1024 * 1024,
        "signature": b"",
    },
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _model_roots() -> list[Path]:
    """Return portable package model locations, never a user-profile cache."""
    roots: list[Path] = []
    executable_dir = Path(sys.executable).resolve().parent
    roots.append(executable_dir / "models")
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        roots.append(Path(meipass) / "models")
    roots.append(executable_dir / "_internal" / "models")
    # Source checkout layout: repository root/models.
    roots.append(Path(__file__).resolve().parents[2] / "models")
    if MODEL_DIR is not None:
        roots.insert(0, MODEL_DIR)
    return list(dict.fromkeys(roots))


def _expected_sha256(asset: dict[str, object]) -> str:
    expected = str(asset["sha256"]).lower()
    if len(expected) != 64 or any(char not in "0123456789abcdef" for char in expected):
        raise ValueError("Invalid pinned SHA-256 for model asset")
    return expected


def _is_valid(path: Path, asset: dict[str, object]) -> bool:
    """Validate a local model; inaccessible/missing files are simply unavailable."""
    try:
        if not path.is_file() or path.stat().st_size > int(asset["max_bytes"]):
            return False
        with path.open("rb") as stream:
            signature = stream.read(12)
        expected_signature = bytes(asset["signature"])
        signature_ok = not expected_signature or 0 <= signature.find(expected_signature) <= 8
        return signature_ok and sha256_file(path) == _expected_sha256(asset)
    except (OSError, UnicodeError, ValueError, IndexError, KeyError, TypeError):
        return False


def asset_path(asset_id: str, model_dir: Path | None = None) -> Path:
    """Resolve a model from the unpacked application folder."""
    try:
        asset = ASSETS[asset_id]
    except KeyError as exc:
        raise ValueError(f"Unknown model asset: {asset_id}") from exc
    filename = str(asset["filename"])
    if model_dir is not None:
        return model_dir / filename
    for root in _model_roots():
        candidate = root / filename
        if candidate.is_file():
            return candidate
    # Return the canonical portable location for a useful missing-file error.
    return _model_roots()[0] / filename


def download_asset(asset_id: str, model_dir: Path | None = None) -> Path:
    """Backward-compatible name: resolve and verify a local model; never download."""
    try:
        asset = ASSETS[asset_id]
    except KeyError as exc:
        raise ValueError(f"Unknown model asset: {asset_id}") from exc

    candidates = [asset_path(asset_id, model_dir)]
    if model_dir is None:
        candidates = [root / str(asset["filename"]) for root in _model_roots()]
    for candidate in candidates:
        if _is_valid(candidate, asset):
            return candidate
    searched = ", ".join(str(path.parent) for path in candidates)
    raise FileNotFoundError(
        f"Модель HumanPro «{asset_id}» не найдена или повреждена. "
        f"Ожидаемый файл: {asset['filename']}. Проверены папки: {searched}. "
        "Скачивание отключено: распакуйте полный архив HumanPro с папкой models."
    )


def ensure_required_models(model_dir: Path | None = None) -> dict[str, Path]:
    """Verify all core local models without network access or file creation."""
    with _MODEL_LOCK:
        return {
            asset_id: download_asset(asset_id, model_dir)
            for asset_id in ("face_landmarker", "selfie_segmentation", "face_parsing")
        }
