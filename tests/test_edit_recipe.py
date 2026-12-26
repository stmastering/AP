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


def test_recipe_from_settings_captures_complete_batch_snapshot() -> None:
    recipe = EditRecipe.from_settings({
        "retouch_enabled": True,
        "retouch_strength": 73,
        "lut_id": "portrait.cube",
        "lut_strength": 42,
        "lut_mode": "soft_light",
        "temperature": -8,
        "tint": 11,
        "face_temperature": 17,
        "noise_luminance": 24,
        "noise_color": 19,
        "sharpen_amount": 31,
    })

    assert recipe == EditRecipe(
        retouch_enabled=True,
        retouch_strength=73,
        lut_id="portrait.cube",
        lut_strength=42,
        lut_mode="soft_light",
        temperature=-8,
        tint=11,
        face_temperature=17,
        noise_luminance=24,
        noise_color=19,
        sharpen_amount=31,
    )


def test_recipe_from_settings_uses_legacy_photo_defaults() -> None:
    assert EditRecipe.from_settings({}) == EditRecipe(
        retouch_strength=65,
        lut_strength=0,
    )


@pytest.mark.parametrize(
    "settings",
    [
        {"retouch_enabled": "false"},
        {"retouch_enabled": 1},
        {"retouch_strength": "75"},
        {"retouch_strength": 75.5},
        {"lut_strength": True},
        {"temperature": "10"},
        {"lut_id": 42},
        {"lut_id": "   "},
        {"lut_mode": []},
        {"version": "1"},
    ],
)
def test_recipe_from_settings_rejects_malformed_persisted_values(settings: dict) -> None:
    with pytest.raises((TypeError, ValueError)):
        EditRecipe.from_settings(settings)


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
    with pytest.raises((TypeError, ValueError)):
        EditRecipe(**kwargs)


def test_recipe_rejects_unknown_fields() -> None:
    with pytest.raises(ValueError, match="Unknown edit recipe fields"):
        EditRecipe.from_json('{"version":1,"surprise":true}')


def test_recipe_rejects_non_string_lut_mode() -> None:
    with pytest.raises(ValueError, match="blend mode"):
        EditRecipe(lut_mode=[])


def test_recipe_rejects_non_object_json() -> None:
    with pytest.raises(TypeError, match="JSON object"):
        EditRecipe.from_json("[]")



def test_sanitized_settings_recover_each_invalid_field_independently() -> None:
    recipe = EditRecipe.from_settings_sanitized({
        "retouch_enabled": "yes",
        "retouch_strength": 82,
        "lut_id": "   ",
        "temperature": "warm",
        "lut_mode": "unknown",
        "noise_color": 24,
    })

    assert recipe.retouch_enabled is False
    assert recipe.retouch_strength == 82
    assert recipe.lut_id is None
    assert recipe.temperature == 0
    assert recipe.lut_mode == "normal"
    assert recipe.noise_color == 24


def test_sanitized_settings_preserve_legacy_defaults() -> None:
    assert EditRecipe.from_settings_sanitized({}) == EditRecipe(
        retouch_strength=65,
        lut_strength=0,
    )


def test_curve_recipe_round_trip_and_validation():
    curves = {
        "master": [[0, 0], [0.25, 0.35], [1, 1]],
        "red": [[0, 0], [1, 1]],
        "green": [[0, 0], [0.7, 0.8], [1, 1]],
        "blue": [[0, 0], [1, 1]],
    }
    recipe = EditRecipe(exposure=1.25, tone_mapper="basic", curves=curves)
    restored = EditRecipe.from_json(recipe.to_json())
    assert restored == recipe
    assert restored.exposure == 1.25
    assert restored.curves["master"][1] == (0.25, 0.35)


def test_recipe_rejects_invalid_exposure_and_curve_points():
    with pytest.raises(ValueError, match="exposure"):
        EditRecipe(exposure=5.1)
    with pytest.raises(ValueError, match="increase"):
        EditRecipe(curves={"master": [[0, 0], [0.7, 0.5], [0.6, 0.8], [1, 1]]})


def test_sanitized_settings_recover_invalid_curve_without_losing_exposure():
    recipe = EditRecipe.from_settings_sanitized({
        "exposure": 1.5,
        "curves": {"master": [[0, 0], [0.8, 0.4], [0.2, 0.9], [1, 1]]},
    })
    assert recipe.exposure == 1.5
    assert recipe.curves["master"] == ((0.0, 0.0), (1.0, 1.0))
