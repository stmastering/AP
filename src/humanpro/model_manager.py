from __future__ import annotations

import gzip
import hashlib
import os
import sys
import tempfile
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path
from threading import Lock

MODEL_DIR = Path(os.environ["HUMANPRO_MODEL_DIR"]) if os.environ.get("HUMANPRO_MODEL_DIR") else None
_MODEL_LOCK = Lock()

ASSETS = {
    "abpn_smooth": {
        "filename": "skin-smooth-512-gpu.tflite",
        "url": "https://huggingface.co/ellyxeo/skin-retouch-gpu/resolve/main/skin-smooth-512-gpu.tflite.gz",
        "compressed": True,
        "sha256": "c50b14b594f5136bccbf35ff11ea20c075f681ad4d088ecbc24466cdab52b043",
        "max_bytes": 100 * 1024 * 1024,
        "signature": b"TFL3",
    },
    "abpn_blemish": {
        "filename": "skin-blemish-768-gpu.tflite",
        "url": "https://huggingface.co/ellyxeo/skin-retouch-gpu/resolve/main/skin-blemish-768-gpu.tflite.gz",
        "compressed": True,
        "sha256": "8dce541ec9c75fec40e85433832b4c781b9b7d7f23dfcbc93635bd222fdccfc5",
        "max_bytes": 100 * 1024 * 1024,
        "signature": b"TFL3",
    },
    "face_landmarker": {
        "filename": "face_landmarker.task",
        "url": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        "compressed": False,
        "sha256": "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
        "max_bytes": 30 * 1024 * 1024,
        "signature": b"PK",
    },
    "face_parsing": {
        "filename": "resnet18_v2.onnx",
        "url": "https://github.com/yakhyo/face-parsing/releases/download/weights/resnet18_v2.onnx",
        "compressed": False,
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
    if MODEL_DIR is not None:
        return [MODEL_DIR]
    if not getattr(sys, "frozen", False):
        return [Path(__file__).resolve().parents[2] / "models"]
    executable_dir = Path(sys.executable).resolve().parent
    roots = [executable_dir / "models"]
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        roots.append(Path(meipass) / "models")
    roots.append(executable_dir / "_internal" / "models")
    roots.append(Path(__file__).resolve().parents[2] / "models")
    return list(dict.fromkeys(roots))


def _expected_sha256(asset: dict[str, object]) -> str:
    expected = str(asset["sha256"]).lower()
    if len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
        raise ValueError("Invalid pinned SHA-256 for model asset")
    return expected


def _is_valid(path: Path, asset: dict[str, object]) -> bool:
    try:
        if not path.is_file() or path.stat().st_size > int(asset["max_bytes"]):
            return False
        with path.open("rb") as stream:
            signature = stream.read(12)
        expected_signature = bytes(asset["signature"])
        signature_ok = not expected_signature or 0 <= signature.find(expected_signature) <= 8
        return signature_ok and sha256_file(path) == _expected_sha256(asset)
    except (OSError, ValueError, KeyError, TypeError):
        return False


def asset_path(asset_id: str, model_dir: Path | None = None) -> Path:
    try:
        asset = ASSETS[asset_id]
    except KeyError as exc:
        raise ValueError(f"Unknown model asset: {asset_id}") from exc
    root = model_dir or _model_roots()[0]
    return root / str(asset["filename"])


def download_asset(
    asset_id: str,
    model_dir: Path | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> Path:
    try:
        asset = ASSETS[asset_id]
    except KeyError as exc:
        raise ValueError(f"Unknown model asset: {asset_id}") from exc

    destination = asset_path(asset_id, model_dir)
    with _MODEL_LOCK:
        if _is_valid(destination, asset):
            return destination
        destination.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".part", dir=destination.parent)
        os.close(fd)
        temp_path = Path(temp_name)
        unpacked_path: Path | None = None
        try:
            request = urllib.request.Request(
                str(asset["url"]),
                headers={"User-Agent": "Auto-Portraits/1.0", "Accept": "*/*"},
            )
            with urllib.request.urlopen(request, timeout=60) as response, temp_path.open("wb") as out:
                total = int(response.headers.get("Content-Length", "0") or 0)
                downloaded = 0
                while chunk := response.read(1024 * 1024):
                    downloaded += len(chunk)
                    if downloaded > int(asset["max_bytes"]) * (2 if asset["compressed"] else 1):
                        raise OSError(f"Download too large for {asset_id}")
                    out.write(chunk)
                    if progress:
                        progress(downloaded, total)
            if asset["compressed"]:
                unpacked_path = temp_path.with_suffix(".unpacked")
                with gzip.open(temp_path, "rb") as source, unpacked_path.open("wb") as target:
                    while chunk := source.read(1024 * 1024):
                        target.write(chunk)
                        if target.tell() > int(asset["max_bytes"]):
                            raise OSError(f"Unpacked model too large for {asset_id}")
                temp_path.unlink(missing_ok=True)
                temp_path = unpacked_path
            if not _is_valid(temp_path, asset):
                raise OSError(f"Downloaded model failed SHA-256 or file-signature validation: {asset_id}")
            os.replace(temp_path, destination)
            return destination
        finally:
            temp_path.unlink(missing_ok=True)
            if unpacked_path is not None:
                unpacked_path.unlink(missing_ok=True)


def ensure_required_models(
    model_dir: Path | None = None,
    progress: Callable[[str, int, int], None] | None = None,
) -> dict[str, Path]:
    """Download and verify every runtime model into the writable app models folder."""
    result: dict[str, Path] = {}
    for asset_id in ASSETS:
        callback = None
        if progress:
            # Notify the UI before the first network chunk arrives.
            progress(asset_id, 0, 0)
            callback = lambda done, total, key=asset_id: progress(key, done, total)
        last_error: OSError | None = None
        for attempt in range(3):
            try:
                result[asset_id] = download_asset(asset_id, model_dir, callback)
                last_error = None
                break
            except OSError as exc:
                last_error = exc
                if attempt < 2:
                    time.sleep(2 ** attempt)
        if last_error is not None:
            raise OSError(
                f"Не удалось загрузить модель {asset_id} после 3 попыток: {last_error}"
            ) from last_error
    return result
