from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter

MODELS = (
    ("smoothing", "skin-smooth-512-gpu.tflite", (1, 512, 512, 3)),
    ("blemish", "skin-blemish-768-gpu.tflite", (1, 768, 768, 3)),
)
FIXTURES = ("patterned", "midgray", "horizontal", "vertical", "checkerboard")


def make_fixture(height: int, width: int, kind: str) -> np.ndarray:
    y, x, channel = np.indices((height, width, 3), dtype=np.int32)
    if kind == "patterned":
        values = (x * 3 + y * 5 + channel * 47) % 256
    elif kind == "midgray":
        return np.full((height, width, 3), 0.5, dtype=np.float32)
    elif kind == "horizontal":
        values = (x * 255 // (width - 1) + channel * 23) % 256
    elif kind == "vertical":
        values = (y * 255 // (height - 1) + channel * 23) % 256
    elif kind == "checkerboard":
        base = np.where(((x // 8 + y // 8) % 2) == 0, 0.08, 0.92)
        return np.minimum(base + channel * 0.025, 1.0).astype(np.float32)
    else:
        raise ValueError(f"unknown fixture: {kind}")
    return values.astype(np.float32) / 255.0


def main() -> int:
    if len(sys.argv) != 3:
        raise SystemExit("usage: compare_litert_outputs.py <model-directory> <rust-output-directory>")
    model_dir, rust_dir = map(Path, sys.argv[1:])
    for name, filename, shape in MODELS:
        interpreter = Interpreter(model_path=str(model_dir / filename))
        interpreter.allocate_tensors()
        inputs = interpreter.get_input_details()
        outputs = interpreter.get_output_details()
        if len(inputs) != 1 or len(outputs) != 1:
            raise RuntimeError(f"{name}: expected exactly one input and output")
        if tuple(inputs[0]["shape"]) != shape:
            raise RuntimeError(f"{name}: unexpected Python input shape {inputs[0]['shape']}")

        height, width = shape[1:3]
        for fixture_name in FIXTURES:
            fixture = make_fixture(height, width, fixture_name)
            interpreter.set_tensor(inputs[0]["index"], fixture[np.newaxis, ...])
            interpreter.invoke()
            expected = np.asarray(
                interpreter.get_tensor(outputs[0]["index"]), dtype=np.float32
            ).reshape(-1)
            actual_path = rust_dir / f"{name}_{fixture_name}.f32le"
            actual = np.fromfile(actual_path, dtype="<f4")
            if actual.shape != expected.shape:
                raise RuntimeError(
                    f"{name}/{fixture_name}: output element count differs: "
                    f"Rust={actual.size}, Python={expected.size}"
                )
            delta = np.abs(actual - expected)
            max_abs = float(delta.max(initial=0.0))
            mean_abs = float(delta.mean()) if delta.size else 0.0
            print(
                f"{name}/{fixture_name}: max_abs_error={max_abs:.9g}; "
                f"mean_abs_error={mean_abs:.9g}"
            )
            if not np.allclose(actual, expected, rtol=1e-4, atol=1e-5):
                raise RuntimeError(
                    f"{name}/{fixture_name}: Rust/Python LiteRT outputs exceed parity tolerance"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
