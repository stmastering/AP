from __future__ import annotations

import numpy as np
import pytest

from humanpro import render_pipeline
from humanpro.edit_recipe import EditRecipe
from humanpro.render_pipeline import RecipeRenderer


def test_renderer_applies_color_and_detail_stages_in_order(monkeypatch) -> None:
    calls: list[tuple] = []
    monkeypatch.setattr(
        render_pipeline, "apply_lut",
        lambda image, lut_id, strength, mode: (
            calls.append(("lut", lut_id, strength, mode)) or image + 1
        ),
    )
    monkeypatch.setattr(
        render_pipeline, "apply_white_balance",
        lambda image, temperature, tint: (
            calls.append(("wb", temperature, tint)) or image + 2
        ),
    )
    monkeypatch.setattr(
        render_pipeline, "denoise_image",
        lambda image, luminance, color: (
            calls.append(("denoise", luminance, color)) or image + 4
        ),
    )
    monkeypatch.setattr(
        render_pipeline, "sharpen_image",
        lambda image, amount: calls.append(("sharpen", amount)) or image + 8,
    )
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    recipe = EditRecipe(
        lut_id="portrait.cube", lut_strength=40, lut_mode="soft_light",
        temperature=-5, tint=7, noise_luminance=20, noise_color=10,
        sharpen_amount=30,
    )

    result = RecipeRenderer().render(image, recipe)

    assert np.all(result == 15)
    assert calls == [
        ("lut", "portrait.cube", 40, "soft_light"),
        ("wb", -5, 7),
        ("denoise", 20, 10),
        ("sharpen", 30),
    ]


def test_renderer_uses_masked_ai_blend_and_face_white_balance(monkeypatch) -> None:
    calls: list[tuple] = []

    class FakeMasker:
        def mask_and_boxes(self, image):
            return np.full(image.shape[:2], 255, dtype=np.uint8), [(1, 1, 6, 6)]

        def close(self):
            calls.append(("close",))

    class FakeEngine:
        def retouch(self, image, mask, boxes, **kwargs):
            calls.append(("retouch", kwargs["strength"], kwargs["apply_mask"]))
            return image + 3

    monkeypatch.setattr(render_pipeline, "FaceMasker", lambda *args: FakeMasker())
    monkeypatch.setattr(render_pipeline, "download_asset", lambda name: name)
    monkeypatch.setattr(render_pipeline, "get_abpn_engine", lambda: FakeEngine())
    monkeypatch.setattr(
        render_pipeline, "blend_masked_tiled",
        lambda source, edited, mask, strength: (
            calls.append(("blend", strength)) or edited + 5
        ),
    )
    monkeypatch.setattr(
        render_pipeline, "apply_white_balance",
        lambda image, temperature, tint: image,
    )
    monkeypatch.setattr(
        render_pipeline, "apply_face_white_balance",
        lambda image, temperature, mask, strength: (
            calls.append(("face_wb", temperature, strength)) or image + 7
        ),
    )
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    renderer = RecipeRenderer()
    result = renderer.render(
        image,
        EditRecipe(retouch_enabled=True, retouch_strength=63, face_temperature=12),
    )

    assert np.all(result == 15)
    assert calls == [
        ("retouch", 1.0, False),
        ("blend", 63),
        ("face_wb", 12, 100),
    ]
    renderer.close()
    assert calls[-1] == ("close",)


def test_renderer_reports_missing_face_without_failing_when_only_face_wb_requested(monkeypatch) -> None:
    class FakeMasker:
        def mask_and_boxes(self, image):
            return np.zeros(image.shape[:2], dtype=np.uint8), []

        def close(self):
            pass

    monkeypatch.setattr(render_pipeline, "FaceMasker", lambda *args: FakeMasker())
    monkeypatch.setattr(render_pipeline, "download_asset", lambda name: name)
    events: list[tuple[int, str]] = []
    image = np.zeros((8, 8, 3), dtype=np.uint8)

    result = RecipeRenderer().render(
        image,
        EditRecipe(face_temperature=15),
        progress=lambda value, message: events.append((value, message)),
    )

    assert np.array_equal(result, image)
    assert any("Анализ лица" in message for _, message in events)


def test_renderer_fails_closed_when_ai_masking_fails(monkeypatch) -> None:
    class BrokenMasker:
        def mask_and_boxes(self, image):
            raise RuntimeError("model unavailable")

        def close(self):
            pass

    monkeypatch.setattr(render_pipeline, "FaceMasker", lambda *args: BrokenMasker())
    monkeypatch.setattr(render_pipeline, "download_asset", lambda name: name)
    image = np.zeros((8, 8, 3), dtype=np.uint8)

    with pytest.raises(RuntimeError, match="AI-ретушь не выполнена"):
        RecipeRenderer().render(
            image, EditRecipe(retouch_enabled=True)
        )


@pytest.mark.parametrize(
    "image",
    [
        np.zeros((8, 8, 3), dtype=np.float32),
        np.zeros((8, 8), dtype=np.uint8),
        np.zeros((0, 8, 3), dtype=np.uint8),
    ],
)
def test_renderer_rejects_invalid_source_image_contract(image: np.ndarray) -> None:
    with pytest.raises(ValueError, match="non-empty uint8 BGR"):
        RecipeRenderer().render(image, EditRecipe())


@pytest.mark.parametrize(
    "bad_result",
    [
        np.zeros((8, 8, 3), dtype=np.float32),
        np.zeros((7, 8, 3), dtype=np.uint8),
        np.zeros((8, 8), dtype=np.uint8),
    ],
)
def test_renderer_rejects_invalid_stage_output(monkeypatch, bad_result: np.ndarray) -> None:
    monkeypatch.setattr(
        render_pipeline, "sharpen_image", lambda image, amount: bad_result
    )
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="preserve the source uint8 BGR dimensions"):
        RecipeRenderer().render(image, EditRecipe(sharpen_amount=20))


def test_renderer_returns_contiguous_source_sized_bgr(monkeypatch) -> None:
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    non_contiguous = np.zeros((8, 16, 3), dtype=np.uint8)[:, ::2]
    monkeypatch.setattr(
        render_pipeline, "sharpen_image", lambda source, amount: non_contiguous
    )
    result = RecipeRenderer().render(image, EditRecipe(sharpen_amount=20))
    assert result.shape == image.shape
    assert result.dtype == np.uint8
    assert result.flags.c_contiguous


def test_renderer_propagates_abpn_backend_failure_without_fallback(monkeypatch) -> None:
    class FakeMasker:
        def mask_and_boxes(self, image):
            return np.full(image.shape[:2], 255, dtype=np.uint8), [(1, 1, 6, 6)]

        def close(self):
            pass

    def fail_backend():
        raise RuntimeError("native ABPN runtime unavailable")

    monkeypatch.setattr(render_pipeline, "FaceMasker", lambda *args: FakeMasker())
    monkeypatch.setattr(render_pipeline, "download_asset", lambda name: name)
    monkeypatch.setattr(render_pipeline, "get_abpn_engine", fail_backend)

    image = np.zeros((8, 8, 3), dtype=np.uint8)
    with pytest.raises(RuntimeError, match="native ABPN runtime unavailable"):
        RecipeRenderer().render(image, EditRecipe(retouch_enabled=True))


def test_renderer_propagates_abpn_inference_failure_without_blending(monkeypatch) -> None:
    class FakeMasker:
        def mask_and_boxes(self, image):
            return np.full(image.shape[:2], 255, dtype=np.uint8), [(1, 1, 6, 6)]

        def close(self):
            pass

    class BrokenEngine:
        def retouch(self, *args, **kwargs):
            raise RuntimeError("native ABPN inference failed")

    monkeypatch.setattr(render_pipeline, "FaceMasker", lambda *args: FakeMasker())
    monkeypatch.setattr(render_pipeline, "download_asset", lambda name: name)
    monkeypatch.setattr(render_pipeline, "get_abpn_engine", lambda: BrokenEngine())
    monkeypatch.setattr(
        render_pipeline, "blend_masked_tiled",
        lambda *args, **kwargs: pytest.fail("failed inference must not be blended"),
    )

    image = np.zeros((8, 8, 3), dtype=np.uint8)
    with pytest.raises(RuntimeError, match="native ABPN inference failed"):
        RecipeRenderer().render(image, EditRecipe(retouch_enabled=True))




def test_renderer_applies_exposure_and_curves_after_white_balance(monkeypatch) -> None:
    calls: list[str] = []
    monkeypatch.setattr(
        render_pipeline, "apply_exposure",
        lambda image, exposure, mapper: calls.append(f"exposure:{exposure}:{mapper}") or image + 1,
    )
    monkeypatch.setattr(
        render_pipeline, "apply_white_balance",
        lambda image, temperature, tint: calls.append("white-balance") or image + 2,
    )
    monkeypatch.setattr(
        render_pipeline, "apply_tone_curves",
        lambda image, curves: calls.append("curves") or image + 4,
    )
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    recipe = EditRecipe(exposure=1.25, tone_mapper="basic")

    result = RecipeRenderer().render(image, recipe)

    assert np.all(result == 7)
    assert calls == ["exposure:1.25:basic", "white-balance", "curves"]
