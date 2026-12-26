from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from humanpro.abpn_native import NativeABPNBackend


FIXTURES = ("patterned", "midgray", "horizontal", "vertical", "checkerboard")


def make_fixture(size: int, kind: str) -> np.ndarray:
    y, x, channel = np.indices((size, size, 3), dtype=np.int32)
    if kind == "patterned":
        values = (x * 3 + y * 5 + channel * 47) % 256
    elif kind == "midgray":
        return np.full((size, size, 3), 0.5, dtype=np.float32)
    elif kind == "horizontal":
        values = (x * 255 // (size - 1) + channel * 23) % 256
    elif kind == "vertical":
        values = (y * 255 // (size - 1) + channel * 23) % 256
    elif kind == "checkerboard":
        base = np.where(((x // 8 + y // 8) % 2) == 0, 0.08, 0.92)
        return np.minimum(base + channel * 0.025, 1.0).astype(np.float32)
    else:
        raise ValueError(f"unknown fixture: {kind}")
    return values.astype(np.float32) / 255.0


def main() -> int:
    if len(sys.argv) != 4:
        raise SystemExit(
            "usage: test_native_abpn_ctypes.py <library> <model-directory> <output-directory>"
        )
    library, model_dir, output_dir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    output_dir.mkdir(parents=True, exist_ok=True)
    smooth_path = model_dir / "skin-smooth-512-gpu.tflite"
    blemish_path = model_dir / "skin-blemish-768-gpu.tflite"

    with NativeABPNBackend(library, smooth_path, blemish_path) as backend:
        abi = backend.model_abi()
        if abi["backend"] != "AP Rust LiteRT cdylib":
            raise RuntimeError(f"unexpected backend identity: {abi}")
        for model, size in (("smoothing", 512), ("blemish", 768)):
            for fixture_name in FIXTURES:
                output = backend.infer(model, make_fixture(size, fixture_name))
                expected_shape = (size, size, 3 if model == "smoothing" else 1)
                if output.shape != expected_shape or output.dtype != np.float32:
                    raise RuntimeError(
                        f"{model}/{fixture_name}: invalid adapter output "
                        f"{output.shape}/{output.dtype}"
                    )
                output.astype("<f4", copy=False).tofile(
                    output_dir / f"{model}_{fixture_name}.f32le"
                )
                print(
                    f"{model}/{fixture_name}: ctypes ABI OK; "
                    f"output_shape={output.shape}"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
