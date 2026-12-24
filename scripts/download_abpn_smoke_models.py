from __future__ import annotations

import gzip
import hashlib
import sys
import urllib.request
from pathlib import Path

ASSETS = {
    "skin-smooth-512-gpu.tflite": (
        "https://huggingface.co/ellyxeo/skin-retouch-gpu/resolve/main/skin-smooth-512-gpu.tflite.gz",
        "c50b14b594f5136bccbf35ff11ea20c075f681ad4d088ecbc24466cdab52b043",
    ),
    "skin-blemish-768-gpu.tflite": (
        "https://huggingface.co/ellyxeo/skin-retouch-gpu/resolve/main/skin-blemish-768-gpu.tflite.gz",
        "8dce541ec9c75fec40e85433832b4c781b9b7d7f23dfcbc93635bd222fdccfc5",
    ),
}


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit("usage: download_abpn_smoke_models.py <output-directory>")
    output = Path(sys.argv[1])
    output.mkdir(parents=True, exist_ok=True)

    for filename, (url, expected_sha256) in ASSETS.items():
        destination = output / filename
        request = urllib.request.Request(
            url,
            headers={"User-Agent": "Auto-Portraits-LiteRT-CI/1.0", "Accept": "*/*"},
        )
        with urllib.request.urlopen(request, timeout=120) as response:
            compressed = response.read()
        model = gzip.decompress(compressed)
        actual_sha256 = hashlib.sha256(model).hexdigest()
        if actual_sha256 != expected_sha256:
            raise RuntimeError(
                f"{filename}: SHA-256 mismatch: expected {expected_sha256}, got {actual_sha256}"
            )
        if model[:8].find(b"TFL3") < 0:
            raise RuntimeError(f"{filename}: missing TFLite flatbuffer signature")
        destination.write_bytes(model)
        print(f"verified {filename}: {len(model)} bytes sha256={actual_sha256}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
