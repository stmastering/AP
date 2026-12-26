from __future__ import annotations

import pytest

import humanpro.abpn as abpn


def test_python_litert_is_default_without_backend_environment(monkeypatch):
    calls = []

    class FakeEngine:
        def __init__(self, **kwargs):
            calls.append(kwargs)

    monkeypatch.delenv("AP_ABPN_BACKEND", raising=False)
    monkeypatch.delenv("AP_ABPN_NATIVE_LIBRARY", raising=False)
    monkeypatch.setattr(abpn, "ABPNRetouchEngine", FakeEngine)

    engine = abpn._create_abpn_engine()

    assert isinstance(engine, FakeEngine)
    assert calls == [{}]


def test_unknown_backend_fails_instead_of_silently_falling_back(monkeypatch):
    monkeypatch.setenv("AP_ABPN_BACKEND", "automatic")

    with pytest.raises(RuntimeError, match="Неизвестный AP_ABPN_BACKEND"):
        abpn._create_abpn_engine()


def test_native_backend_requires_explicit_library_path(monkeypatch):
    monkeypatch.setenv("AP_ABPN_BACKEND", "native")
    monkeypatch.delenv("AP_ABPN_NATIVE_LIBRARY", raising=False)

    with pytest.raises(RuntimeError, match="AP_ABPN_NATIVE_LIBRARY"):
        abpn._create_abpn_engine()


def test_native_backend_is_only_created_when_explicitly_selected(monkeypatch):
    from humanpro import abpn_native

    created = []
    assets = {"abpn_smooth": "smooth.tflite", "abpn_blemish": "blemish.tflite"}

    class FakeBackend:
        def __init__(self, library_path, smoothing_model, blemish_model):
            created.append((library_path, smoothing_model, blemish_model))

    class FakeEngine:
        def __init__(self, inference_backend):
            self.backend = inference_backend

    monkeypatch.setenv("AP_ABPN_BACKEND", "native")
    monkeypatch.setenv("AP_ABPN_NATIVE_LIBRARY", "native.dll")
    monkeypatch.setattr(abpn, "download_asset", lambda name: assets[name])
    monkeypatch.setattr(abpn_native, "NativeABPNBackend", FakeBackend)
    monkeypatch.setattr(abpn, "ABPNRetouchEngine", FakeEngine)

    engine = abpn._create_abpn_engine()

    assert isinstance(engine.backend, FakeBackend)
    assert created == [("native.dll", "smooth.tflite", "blemish.tflite")]
