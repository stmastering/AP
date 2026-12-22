from __future__ import annotations

from threading import RLock
from time import perf_counter

# DirectML does not support concurrent Run calls on the same session.
# Serialize all ONNX inference in this process to avoid overlapping GPU work.
_INFERENCE_LOCK = RLock()
_DIAGNOSTICS_LOCK = RLock()
_SESSION_DIAGNOSTICS: list[dict[str, str]] = []
_FALLBACK_ERRORS: list[str] = []
_INFERENCE_METRICS: list[dict[str, float | int]] = []


def run_inference(session: object, output_names: list[str], inputs: dict[str, object]):
    """Run ONNX inference serially across all sessions."""
    started = perf_counter()
    with _INFERENCE_LOCK:
        result = session.run(output_names, inputs)
    elapsed = perf_counter() - started
    with _DIAGNOSTICS_LOCK:
        _INFERENCE_METRICS.append({"seconds": elapsed, "timestamp": started})
        del _INFERENCE_METRICS[:-100]
    return result


def _process_memory_mb() -> float | None:
    """Return current process working set (Windows) or peak RSS (POSIX)."""
    try:
        import os
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            class ProcessMemoryCounters(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = ProcessMemoryCounters()
            counters.cb = ctypes.sizeof(counters)
            psapi = ctypes.WinDLL("Psapi.dll")
            kernel32 = ctypes.WinDLL("Kernel32.dll")
            ok = psapi.GetProcessMemoryInfo(
                kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
            )
            if ok:
                return round(counters.WorkingSetSize / (1024 * 1024), 1)
        else:
            import resource

            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            return round(peak / (1024 if peak > 10**7 else 1), 1)
    except (ImportError, AttributeError, OSError, TypeError, ValueError):
        return None
    return None


def runtime_diagnostics() -> dict[str, object]:
    """Return provider availability, selected providers, and fallback errors."""
    try:
        import onnxruntime as ort
        available = list(ort.get_available_providers())
    except ImportError:
        available = []
    with _DIAGNOSTICS_LOCK:
        return {
            "available_providers": available,
            "sessions": [dict(item) for item in _SESSION_DIAGNOSTICS],
            "fallback_errors": list(_FALLBACK_ERRORS),
            "process_memory_mb": _process_memory_mb(),
            "inference_count": len(_INFERENCE_METRICS),
            "recent_inference_seconds": [
                round(float(item["seconds"]), 4) for item in _INFERENCE_METRICS[-10:]
            ],
        }


def _record_session(session: object, requested: list[str], fallback_error: str | None = None):
    actual = list(session.get_providers())
    with _DIAGNOSTICS_LOCK:
        _SESSION_DIAGNOSTICS.append({
            "requested": ", ".join(requested),
            "actual": ", ".join(actual),
        })
        del _SESSION_DIAGNOSTICS[:-20]
        if fallback_error:
            _FALLBACK_ERRORS.append(fallback_error)
            del _FALLBACK_ERRORS[:-20]
    return session


def session_configuration(ort: object, prefer_gpu: bool = True):
    """Build conservative ONNX Runtime options with DirectML-first selection."""
    available = ort.get_available_providers()
    providers: list[str] = []
    if prefer_gpu and "DmlExecutionProvider" in available:
        providers.append("DmlExecutionProvider")
    if "CPUExecutionProvider" in available:
        providers.append("CPUExecutionProvider")
    if not providers:
        raise RuntimeError("Не найден совместимый ONNX Runtime execution provider.")
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if providers[0] == "DmlExecutionProvider":
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.enable_mem_pattern = False
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
    else:
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
    return options, providers


def create_session(ort: object, model_path, prefer_gpu: bool = True):
    """Create a DirectML-first session and retry on CPU if DML cannot initialize."""
    options, providers = session_configuration(ort, prefer_gpu=prefer_gpu)
    try:
        session = ort.InferenceSession(
            str(model_path), sess_options=options, providers=providers
        )
        return _record_session(session, providers)
    except Exception as exc:
        if providers[0] != "DmlExecutionProvider" or "CPUExecutionProvider" not in providers:
            raise
        cpu_options, cpu_providers = session_configuration(ort, prefer_gpu=False)
        session = ort.InferenceSession(
            str(model_path), sess_options=cpu_options, providers=cpu_providers
        )
        return _record_session(session, providers, f"{type(exc).__name__}: {exc}")
