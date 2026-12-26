"""Optional ctypes adapter for AP's native LiteRT ABPN shared library.

The normal AP installation continues to use Python LiteRT. This adapter is
opt-in and is only constructed when an explicitly built native library path
is supplied by the caller.
"""
from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path
from threading import Lock
from typing import ClassVar, Self

import numpy as np


class _NativeBuffer(ctypes.Structure):
    _fields_ = [("data", ctypes.POINTER(ctypes.c_float)), ("len", ctypes.c_size_t)]


class NativeABPNBackend:
    """ABPNInferenceBackend implementation backed by the AP Rust cdylib."""

    _MODEL_IDS: ClassVar[dict[str, int]] = {"smoothing": 0, "blemish": 1}
    _OUTPUT_LENGTHS: ClassVar[dict[str, int]] = {
        "smoothing": 512 * 512 * 3,
        "blemish": 768 * 768,
    }
    _INPUT_LENGTHS: ClassVar[dict[str, int]] = {
        "smoothing": 512 * 512 * 3,
        "blemish": 768 * 768 * 3,
    }

    def __init__(
        self,
        library_path: str | Path,
        smoothing_model: str | Path,
        blemish_model: str | Path,
    ) -> None:
        path = Path(library_path)
        if not path.is_file():
            raise FileNotFoundError(f"AP native ABPN library not found: {path}")
        self._lock = Lock()
        self._dll_directory = (
            os.add_dll_directory(str(path.resolve().parent))
            if sys.platform == "win32" else None
        )
        try:
            self._library = ctypes.CDLL(str(path.resolve()))
        except OSError:
            if self._dll_directory is not None:
                self._dll_directory.close()
                self._dll_directory = None
            raise
        self._handle = ctypes.c_void_p()
        try:
            self._configure_abi()
            error = ctypes.create_string_buffer(2048)
            status = self._library.ap_abpn_create(
                str(Path(smoothing_model).resolve()).encode("utf-8"),
                str(Path(blemish_model).resolve()).encode("utf-8"),
                ctypes.byref(self._handle),
                error,
                len(error),
            )
            if status != 0:
                raise RuntimeError(
                    f"AP native ABPN initialization failed ({status}): "
                    f"{error.value.decode('utf-8', errors='replace')}"
                )
        except BaseException:
            try:
                destroy = getattr(self._library, "ap_abpn_destroy", None)
                if self._handle and destroy is not None:
                    destroy(self._handle)
                    self._handle = ctypes.c_void_p()
            finally:
                if self._dll_directory is not None:
                    self._dll_directory.close()
                    self._dll_directory = None
            raise

    def _configure_abi(self) -> None:
        lib = self._library
        lib.ap_abpn_create.argtypes = [
            ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p, ctypes.c_size_t,
        ]
        lib.ap_abpn_create.restype = ctypes.c_int
        lib.ap_abpn_infer.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t, ctypes.POINTER(_NativeBuffer), ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.ap_abpn_infer.restype = ctypes.c_int
        lib.ap_abpn_buffer_free.argtypes = [_NativeBuffer]
        lib.ap_abpn_buffer_free.restype = None
        lib.ap_abpn_destroy.argtypes = [ctypes.c_void_p]
        lib.ap_abpn_destroy.restype = None

    def infer(self, model: str, input_tensor: np.ndarray) -> np.ndarray:
        if model not in self._MODEL_IDS:
            raise ValueError(f"Unknown ABPN model: {model}")
        tensor = np.ascontiguousarray(input_tensor, dtype=np.float32)
        expected = self._INPUT_LENGTHS[model]
        if tensor.size != expected:
            raise ValueError(
                f"{model} input must contain {expected} float32 values, got {tensor.size}"
            )
        if tensor.ndim != 3 or tensor.shape[2] != 3:
            raise ValueError(f"{model} input must be HWC RGB")
        if not np.isfinite(tensor).all() or tensor.min() < 0 or tensor.max() > 1:
            raise ValueError(f"{model} input must be finite and normalized to [0, 1]")

        output = _NativeBuffer()
        error = ctypes.create_string_buffer(2048)
        with self._lock:
            if not self._handle:
                raise RuntimeError("AP native ABPN backend is closed")
            status = self._library.ap_abpn_infer(
                self._handle,
                self._MODEL_IDS[model],
                tensor.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                tensor.size,
                ctypes.byref(output),
                error,
                len(error),
            )
            if status != 0:
                raise RuntimeError(
                    f"AP native ABPN inference failed ({status}): "
                    f"{error.value.decode('utf-8', errors='replace')}"
                )
            try:
                expected_output = self._OUTPUT_LENGTHS[model]
                if not output.data or output.len != expected_output:
                    raise RuntimeError(
                        f"{model} output length mismatch: expected "
                        f"{expected_output}, got {output.len}"
                    )
                result = np.ctypeslib.as_array(
                    output.data, shape=(output.len,)
                ).copy()
            finally:
                self._library.ap_abpn_buffer_free(output)

        shape = (512, 512, 3) if model == "smoothing" else (768, 768, 1)
        result = result.reshape(shape)
        if not np.isfinite(result).all() or result.min() < 0 or result.max() > 1:
            raise RuntimeError(f"{model} native output is not finite normalized [0, 1]")
        return result

    def model_abi(self) -> dict[str, object]:
        return {
            "backend": "AP Rust LiteRT cdylib",
            "models": {
                "smoothing": {"input": [1, 512, 512, 3], "output": [1, 512, 512, 3]},
                "blemish": {"input": [1, 768, 768, 3], "output": [1, 768, 768, 1]},
            },
            "dtype": "float32",
            "layout": "NHWC",
            "normalization": "[0, 1]",
        }

    def close(self) -> None:
        with self._lock:
            if self._handle:
                self._library.ap_abpn_destroy(self._handle)
                self._handle = ctypes.c_void_p()
            if self._dll_directory is not None:
                self._dll_directory.close()
                self._dll_directory = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def __del__(self) -> None:
        # __init__ may fail after creating the lock but before the native
        # handle exists (for example, when the shared library cannot load).
        if hasattr(self, "_lock") and hasattr(self, "_handle"):
            self.close()
