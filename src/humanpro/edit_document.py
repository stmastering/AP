from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from humanpro.edit_recipe import EditRecipe


@dataclass(slots=True)
class EditDocument:
    """UI-independent, non-destructive edit state for one source image.

    The source is identified by its canonical path; pixel data and Qt widgets
    deliberately remain outside this model.
    """

    source_key: str | None = None
    recipe: EditRecipe = field(default_factory=EditRecipe)
    revision: int = 0

    def activate(self, source: str | Path, recipe: EditRecipe | None = None) -> int:
        self.source_key = self.canonical_key(source)
        self.recipe = recipe if recipe is not None else EditRecipe()
        self.revision += 1
        return self.revision

    def clear(self) -> int:
        self.source_key = None
        self.recipe = EditRecipe()
        self.revision += 1
        return self.revision

    def set_recipe(self, recipe: EditRecipe) -> int:
        if not isinstance(recipe, EditRecipe):
            raise TypeError("recipe must be an EditRecipe")
        if self.source_key is None:
            raise RuntimeError("Cannot edit a document without an active source")
        if recipe != self.recipe:
            self.recipe = recipe
            self.revision += 1
        return self.revision

    def belongs_to(self, source: str | Path) -> bool:
        return self.source_key == self.canonical_key(source)

    @staticmethod
    def canonical_key(source: str | Path) -> str:
        return str(Path(source).expanduser().resolve())
