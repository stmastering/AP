from __future__ import annotations

import pytest

from humanpro.render_contract import RenderRequest


def make_request(**changes) -> RenderRequest:
    values = {
        "document_id": "doc-1",
        "generation": 4,
        "source_key": "photo.jpg:sha256:abc",
        "recipe_json": '{"retouch_strength":50,"lut_id":null}',
        "output_size": (1536, 1024),
        "model_fingerprints": (("abpn-smooth", "sha256-a"),),
    }
    values.update(changes)
    return RenderRequest(**values)


def test_generation_rejects_stale_results_without_changing_cache_key() -> None:
    first = make_request(generation=4)
    next_generation = make_request(generation=5)

    assert first.cache_key == next_generation.cache_key
    assert first.belongs_to("doc-1", 4)
    assert not first.belongs_to("doc-1", 5)
    assert not first.belongs_to("doc-2", 4)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"document_id": ""}, "document_id"),
        ({"generation": -1}, "generation"),
        ({"recipe_json": "not-json"}, "valid JSON"),
        ({"recipe_json": "[]"}, "JSON object"),
        ({"output_size": (0, 100)}, "positive integers"),
        ({"purpose": "thumbnail"}, "purpose"),
        ({"purpose": "export", "quality": "interactive"}, "final quality"),
        ({"pipeline_version": 0}, "pipeline_version"),
        (
            {"model_fingerprints": (("abpn", "one"), ("abpn", "two"))},
            "duplicate model names",
        ),
    ],
)
def test_invalid_render_request_is_rejected(changes, message) -> None:
    with pytest.raises(ValueError, match=message):
        make_request(**changes)


def test_cache_key_changes_when_render_inputs_change() -> None:
    baseline = make_request()
    changed = [
        make_request(source_key="photo.jpg:sha256:other"),
        make_request(recipe_json='{"retouch_strength":75,"lut_id":null}'),
        make_request(output_size=(1920, 1280)),
        make_request(geometry_key="rotate-90"),
        make_request(model_fingerprints=(("abpn-smooth", "sha256-b"),)),
        make_request(pipeline_version=2),
    ]

    assert all(item.cache_key != baseline.cache_key for item in changed)


def test_model_fingerprints_are_canonicalized() -> None:
    first = make_request(
        model_fingerprints=(("abpn-smooth", "sha256-a"), ("face-parser", "sha256-b"))
    )
    second = make_request(
        model_fingerprints=(("face-parser", "sha256-b"), ("abpn-smooth", "sha256-a"))
    )

    assert first.cache_key == second.cache_key
    assert first.model_fingerprints == second.model_fingerprints
