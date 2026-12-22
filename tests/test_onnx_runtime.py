from __future__ import annotations

from types import SimpleNamespace

from humanpro.onnx_runtime import create_session, runtime_diagnostics, session_configuration


class _Options:
    pass


class _FakeOrt:
    class GraphOptimizationLevel:
        ORT_ENABLE_ALL = "all"

    class ExecutionMode:
        ORT_SEQUENTIAL = "sequential"

    SessionOptions = _Options

    def __init__(self, providers, fail_directml=False):
        self._providers = providers
        self.fail_directml = fail_directml
        self.calls = []

    def get_available_providers(self):
        return self._providers

    def InferenceSession(self, path, sess_options, providers):
        self.calls.append(providers)
        if self.fail_directml and providers[0] == "DmlExecutionProvider":
            raise RuntimeError("DirectML device unavailable")
        return SimpleNamespace(get_providers=lambda: providers)


def test_directml_is_preferred_and_uses_safe_session_options():
    ort = _FakeOrt(["DmlExecutionProvider", "CPUExecutionProvider"])
    options, providers = session_configuration(ort)

    assert providers == ["DmlExecutionProvider", "CPUExecutionProvider"]
    assert options.execution_mode == "sequential"
    assert options.enable_mem_pattern is False
    assert options.intra_op_num_threads == 1
    assert options.inter_op_num_threads == 1


def test_cpu_is_used_when_directml_is_not_available():
    ort = _FakeOrt(["CPUExecutionProvider"])
    options, providers = session_configuration(ort)

    assert providers == ["CPUExecutionProvider"]
    assert options.intra_op_num_threads == 4


def test_session_retries_on_cpu_when_directml_initialization_fails():
    ort = _FakeOrt(
        ["DmlExecutionProvider", "CPUExecutionProvider"],
        fail_directml=True,
    )
    session = create_session(ort, "model.onnx")

    assert ort.calls == [
        ["DmlExecutionProvider", "CPUExecutionProvider"],
        ["CPUExecutionProvider"],
    ]
    assert session.get_providers() == ["CPUExecutionProvider"]



def test_run_inference_serializes_calls_across_threads():
    from threading import Event, Lock, Thread
    from time import sleep

    from humanpro.onnx_runtime import run_inference

    class Session:
        def __init__(self):
            self.guard = Lock()
            self.active = 0
            self.max_active = 0

        def run(self, outputs, inputs):
            with self.guard:
                self.active += 1
                self.max_active = max(self.max_active, self.active)
            sleep(0.02)
            with self.guard:
                self.active -= 1
            return ["ok"]

    session = Session()
    start = Event()

    def invoke():
        start.wait()
        run_inference(session, ["output"], {"input": 1})

    threads = [Thread(target=invoke) for _ in range(6)]
    for thread in threads:
        thread.start()
    start.set()
    for thread in threads:
        thread.join()

    assert session.max_active == 1



def test_run_inference_records_bounded_timing_diagnostics():
    from humanpro.onnx_runtime import run_inference

    class Session:
        def run(self, outputs, inputs):
            return ["ok"]

    before = runtime_diagnostics()["inference_count"]
    assert run_inference(Session(), ["output"], {"input": 1}) == ["ok"]
    diagnostics = runtime_diagnostics()

    assert diagnostics["inference_count"] == min(before + 1, 100)
    assert diagnostics["recent_inference_seconds"]
    assert diagnostics["recent_inference_seconds"][-1] >= 0
