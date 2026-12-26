from __future__ import annotations

from pathlib import Path

import pytest

from humanpro.edit_document import EditDocument
from humanpro.edit_recipe import EditRecipe


def test_activate_binds_source_and_recipe(tmp_path: Path) -> None:
    source = tmp_path / "portrait.jpg"
    recipe = EditRecipe(lut_id="film.cube", lut_strength=42)
    document = EditDocument()

    revision = document.activate(source, recipe)

    assert revision == 1
    assert document.belongs_to(source)
    assert document.recipe == recipe


def test_recipe_updates_are_versioned_and_immutable(tmp_path: Path) -> None:
    source = tmp_path / "portrait.jpg"
    document = EditDocument()
    document.activate(source)
    original_revision = document.revision
    recipe = EditRecipe(temperature=15)

    revision = document.set_recipe(recipe)

    assert revision == original_revision + 1
    assert document.recipe is recipe
    assert document.set_recipe(recipe) == revision


def test_document_rejects_recipe_without_active_source() -> None:
    with pytest.raises(RuntimeError, match="active source"):
        EditDocument().set_recipe(EditRecipe(temperature=5))


def test_document_rejects_unvalidated_recipe(tmp_path: Path) -> None:
    document = EditDocument()
    document.activate(tmp_path / "portrait.jpg")

    with pytest.raises(TypeError, match="EditRecipe"):
        document.set_recipe({"temperature": 5})  # type: ignore[arg-type]


def test_clear_invalidates_source_and_resets_recipe(tmp_path: Path) -> None:
    source = tmp_path / "portrait.jpg"
    document = EditDocument()
    document.activate(source, EditRecipe(temperature=20))

    revision = document.clear()

    assert revision == 2
    assert document.source_key is None
    assert document.recipe == EditRecipe()
    assert not document.belongs_to(source)


def test_switching_source_resets_previous_recipe(tmp_path: Path) -> None:
    first = tmp_path / "first.jpg"
    second = tmp_path / "second.jpg"
    document = EditDocument()
    document.activate(first, EditRecipe(temperature=30))

    document.activate(second)

    assert document.belongs_to(second)
    assert not document.belongs_to(first)
    assert document.recipe == EditRecipe()
