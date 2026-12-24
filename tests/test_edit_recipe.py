from __future__ import annotations

import pytest

from humanpro.edit_recipe import EditRecipe


def test_recipe_round_trip_is_deterministic() -> None:
    recipe = EditRecipe(
        retouch_enabled=True,
        retouch_strength=72,
        lut_id="Fuji Pro 400_FPE.cube",
        lut_strength=64,
        lut_mode="soft_light",
        temperature=-12,
        tint=8,
        face_temperature=14,
        noise_luminance=35,
        noise_color=22,
        sharpen_amount=48,
    )
    payload = recipe.to_json()
    assert EditRecipe.from_json(payload) == recipe
    assert EditRecipe.from_json(payload).to_json() == payload


def test_recipe_defaults_are_safe_and_non_destructive() -> None:
    recipe = EditRecipe()
    assert recipe.retouch_enabled is False
    assert recipe.lut_id is None
    assert recipe.retouch_strength == 50
    assert recipe.temperature == 0
    assert recipe.tint == 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"retouch_strength": -1},
        {"retouch_strength": 101},
        {"lut_strength": 101},
        {"temperature": -101},
        {"tint": 101},
        {"face_temperature": -101},
        {"noise_luminance": -1},
        {"noise_color": 101},
        {"sharpen_amount": True},
        {"lut_mode": "unknown"},
        {"version": 999},
        {"retouch_strength": True},
    ],
)
def test_recipe_rejects_invalid_values(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        EditRecipe(**kwargs)


def test_recipe_rejects_unknown_fields() -> None:
    with pytest.raises(ValueError, match="Unknown edit recipe fields"):
        EditRecipe.from_json('{"version":1,"surprise":true}')


def test_recipe_rejects_non_string_lut_mode() -> None:
    with pytest.raises(ValueError, match="blend mode"):
        EditRecipe(lut_mode=[])


def test_recipe_rejects_non_object_json() -> None:
    with pytest.raises(ValueError, match="JSON object"):
        EditRecipe.from_json("[]")
