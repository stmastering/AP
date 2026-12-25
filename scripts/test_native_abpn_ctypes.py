from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from humanpro.abpn_native import NativeABPNBackend  # noqa: E402


def patterned_input(size: int) -> np.ndarray:
    y, x, channel = np.indices((size, size, 3), dtype=np.int32)
    return ((x * 3 + y * 5 + channel * 47) % 256).astype(np.float32) / 255.0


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
            output = backend.infer(model, patterned_input(size))
            expected_shape = (size, size, 3 if model == "smoothing" else 1)
            if output.shape != expected_shape or output.dtype != np.float32:
                raise RuntimeError(
                    f"{model}: invalid adapter output {output.shape}/{output.dtype}"
                )
            output.astype("<f4", copy=False).tofile(output_dir / f"{model}.f32le")
            print(f"{model}: ctypes ABI OK; output_shape={output.shape}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
