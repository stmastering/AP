from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from humanpro.abpn import ABPNRetouchEngine


class _FakeInterpreter:
    def __init__(self, input_shape, output_shape, value, output_dtype=np.float32):
        self.input_shape = np.array(input_shape, dtype=np.int32)
        self.output_shape = np.array(output_shape, dtype=np.int32)
        self.value = value
        self.output_dtype = output_dtype
        self.input = None

    def allocate_tensors(self):
        pass

    def get_input_details(self):
        return [{"shape": self.input_shape, "dtype": np.float32, "index": 0}]

    def get_output_details(self):
        return [{"shape": self.output_shape, "dtype": self.output_dtype, "index": 1}]

    def set_tensor(self, _index, value):
        self.input = value

    def invoke(self):
        assert self.input is not None
        assert np.isfinite(self.input).all()

    def get_tensor(self, _index):
        return np.full(self.output_shape, self.value, dtype=np.float32)


def _engine(smooth=0.8, blemish=0.0):
    return ABPNRetouchEngine(
        smooth_interpreter=_FakeInterpreter((1,512,512,3),(1,512,512,3),smooth),
        blemish_interpreter=_FakeInterpreter((1,768,768,3),(1,768,768,1),blemish),
    )


def test_injected_interpreters_do_not_import_litert(monkeypatch):
    import builtins

    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "ai_edge_litert.interpreter":
            raise AssertionError("Injected interpreters must not load LiteRT")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    engine = _engine()
    assert engine.model_abi()["smoothing"]["inputs"][0]["shape"] == [1, 512, 512, 3]


def test_abpn_reports_runtime_tensor_abi_without_assuming_signatures():
    abi = _engine().model_abi()
    assert abi["smoothing"]["inputs"] == [{
        "name": "", "index": 0, "shape": [1, 512, 512, 3], "dtype": "float32",
    }]
    assert abi["smoothing"]["outputs"][0]["shape"] == [1, 512, 512, 3]
    assert abi["blemish"]["inputs"][0]["shape"] == [1, 768, 768, 3]
    assert abi["blemish"]["outputs"][0]["shape"] == [1, 768, 768, 1]
    assert abi["smoothing"]["signatures"] is None
    assert abi["blemish"]["signatures"] is None


def test_abpn_rejects_non_float32_output_tensors():
    bad_smooth = _FakeInterpreter(
        (1,512,512,3), (1,512,512,3), 0.5, output_dtype=np.uint8
    )
    good_blemish = _FakeInterpreter(
        (1,768,768,3), (1,768,768,1), 0.0
    )
    with pytest.raises(RuntimeError, match="несовместимый выход"):
        ABPNRetouchEngine(
            smooth_interpreter=bad_smooth,
            blemish_interpreter=good_blemish,
        )


def test_abpn_preserves_pixels_outside_existing_skin_mask():
    engine = _engine()
    image = np.full((180,180,3), 80, dtype=np.uint8)
    mask = np.zeros((180,180), dtype=np.uint8)
    mask[40:140,40:140] = 255
    result = engine.retouch(image,mask,[(45,35,135,145)],strength=1.0)
    assert result.shape == image.shape and result.dtype == np.uint8
    assert np.array_equal(result[0:25,0:25], image[0:25,0:25])
    assert np.any(result[65:115,65:115] != image[65:115,65:115])


@pytest.mark.parametrize(
    "box",
    [
        (10, 10, 10, 80),
        (10, 80, 80, 10),
        (10, 10, float("nan"), 80),
        (10, 10, 80),
    ],
)
def test_abpn_rejects_invalid_face_boxes(box):
    engine = _engine()
    image = np.full((90, 100, 3), 93, dtype=np.uint8)
    mask = np.full(image.shape[:2], 255, dtype=np.uint8)
    with pytest.raises(ValueError, match="ABPN:"):
        engine.retouch(image, mask, [box])


@pytest.mark.parametrize(
    "image, mask",
    [
        (np.zeros((20, 20, 3), dtype=np.float32), np.zeros((20, 20), dtype=np.uint8)),
        (np.zeros((20, 20, 3), dtype=np.uint8), np.zeros((20, 20), dtype=np.float32)),
        (np.zeros((20, 20), dtype=np.uint8), np.zeros((20, 20), dtype=np.uint8)),
        (np.zeros((0, 20, 3), dtype=np.uint8), np.zeros((0, 20), dtype=np.uint8)),
    ],
)
def test_abpn_rejects_invalid_image_or_mask_contract(image, mask):
    engine = _engine()
    with pytest.raises(ValueError):
        engine.retouch(image, mask, [(1, 1, 10, 10)])


def test_abpn_rejects_non_finite_strength():
    engine = _engine()
    image = np.zeros((20, 20, 3), dtype=np.uint8)
    mask = np.full((20, 20), 255, dtype=np.uint8)
    with pytest.raises(ValueError, match="конечным числом"):
        engine.retouch(image, mask, [(1, 1, 10, 10)], strength=float("nan"))


def test_abpn_strength_zero_is_noop_without_model_invocation():
    engine = _engine()
    image = np.full((90,100,3), 93, dtype=np.uint8)
    result = engine.retouch(image,np.full(image.shape[:2],255,np.uint8),
                            [(10,10,80,80)],strength=0)
    assert np.array_equal(result,image)


def test_abpn_uses_neural_blemish_map_and_reports_progress():
    engine = _engine(blemish=0.6)
    image = np.full((160,160,3), 100, dtype=np.uint8)
    mask = np.full(image.shape[:2],255,dtype=np.uint8)
    progress=[]
    result=engine.retouch(image,mask,[(20,20,140,140)],strength=0.7,
                          progress=lambda done,total: progress.append((done,total)))
    assert result.shape == image.shape
    assert progress == [(1,1)]


def test_abpn_rejects_unexpected_tensor_shape():
    bad = _FakeInterpreter((1,256,256,3),(1,512,512,3),0.5)
    good = _FakeInterpreter((1,768,768,3),(1,768,768,1),0.0)
    with pytest.raises(RuntimeError,match="несовместимый вход"):
        ABPNRetouchEngine(smooth_interpreter=bad,blemish_interpreter=good)


def test_abpn_serializes_concurrent_calls_on_shared_interpreters():
    engine = _engine()
    image = np.full((120, 120, 3), 90, dtype=np.uint8)
    mask = np.full(image.shape[:2], 255, dtype=np.uint8)

    def process(_):
        return engine.retouch(image, mask, [(15, 15, 105, 105)], strength=0.8)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(process, range(2)))

    assert len(results) == 2
    assert all(result.shape == image.shape for result in results)
    assert all(result.dtype == np.uint8 for result in results)



def test_abpn_accepts_ap_owned_inference_backend_without_changing_pixel_pipeline():
    class FakeBackend:
        def __init__(self):
            self.calls = []

        def infer(self, model, input_tensor):
            self.calls.append((model, input_tensor.shape, input_tensor.dtype))
            if model == "smoothing":
                return np.full((512, 512, 3), 0.8, dtype=np.float32)
            if model == "blemish":
                return np.zeros((768, 768, 1), dtype=np.float32)
            raise AssertionError(f"unexpected model: {model}")

        def model_abi(self):
            return {"backend": "test-double"}

    backend = FakeBackend()
    engine = ABPNRetouchEngine(inference_backend=backend)
    image = np.full((160, 160, 3), 100, dtype=np.uint8)
    mask = np.full(image.shape[:2], 255, dtype=np.uint8)

    result = engine.retouch(image, mask, [(20, 20, 140, 140)], strength=0.7)

    assert result.shape == image.shape
    assert result.dtype == np.uint8
    assert backend.calls == [
        ("smoothing", (512, 512, 3), np.dtype(np.float32)),
        ("blemish", (768, 768, 3), np.dtype(np.float32)),
    ]
    assert engine.model_abi() == {"backend": "test-double"}


def test_abpn_rejects_mixing_backend_and_interpreters():
    with pytest.raises(ValueError, match="backend нельзя совмещать"):
        ABPNRetouchEngine(
            smooth_interpreter=_FakeInterpreter((1,512,512,3),(1,512,512,3),0.8),
            blemish_interpreter=_FakeInterpreter((1,768,768,3),(1,768,768,1),0.0),
            inference_backend=object(),
        )



def test_abpn_backend_output_shape_is_checked_by_ap_pipeline():
    class WrongShapeBackend:
        def infer(self, model, input_tensor):
            return np.zeros((1, 1, 1), dtype=np.float32)

        def model_abi(self):
            return {}

    engine = ABPNRetouchEngine(inference_backend=WrongShapeBackend())
    image = np.full((100, 100, 3), 100, dtype=np.uint8)
    mask = np.full(image.shape[:2], 255, dtype=np.uint8)

    with pytest.raises(RuntimeError, match="ABPN smoothing output shape"):
        engine.retouch(image, mask, [(15, 15, 85, 85)])
