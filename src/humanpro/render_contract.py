from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Literal

RenderPurpose = Literal["preview", "export"]
RenderQuality = Literal["interactive", "final"]

RENDER_PIPELINE_VERSION = 1


@dataclass(frozen=True, slots=True)
class RenderRequest:
    """Immutable description of one AP render, independent of the UI toolkit.

    The generation identifies the latest request for a document. It is used to
    reject stale worker results, but deliberately does not participate in the
    cache key: an identical render can be reused across generations.
    """

    document_id: str
    generation: int
    source_key: str
    recipe_json: str
    output_size: tuple[int, int]
    purpose: RenderPurpose = "preview"
    quality: RenderQuality = "interactive"
    geometry_key: str = "identity"
    model_fingerprints: tuple[tuple[str, str], ...] = ()
    pipeline_version: int = RENDER_PIPELINE_VERSION

    def __post_init__(self) -> None:
        for name in ("document_id", "source_key", "geometry_key"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")

        if isinstance(self.generation, bool) or not isinstance(self.generation, int):
            raise TypeError("generation must be an integer")
        if self.generation < 0:
            raise ValueError("generation must not be negative")

        if not isinstance(self.recipe_json, str):
            raise TypeError("recipe_json must be a string")
        try:
            recipe = json.loads(self.recipe_json)
        except json.JSONDecodeError as exc:
            raise ValueError("recipe_json must contain valid JSON") from exc
        if not isinstance(recipe, dict):
            raise ValueError("recipe_json must contain a JSON object")  # noqa: TRY004 - malformed recipe structure is a validation error

        if (
            not isinstance(self.output_size, tuple)
            or len(self.output_size) != 2
            or any(
                isinstance(value, bool) or not isinstance(value, int) or value <= 0
                for value in self.output_size
            )
        ):
            raise ValueError("output_size must be a pair of positive integers")

        if self.purpose not in {"preview", "export"}:
            raise ValueError("purpose must be 'preview' or 'export'")
        if self.quality not in {"interactive", "final"}:
            raise ValueError("quality must be 'interactive' or 'final'")
        if self.purpose == "export" and self.quality != "final":
            raise ValueError("export requests must use final quality")

        if (
            isinstance(self.pipeline_version, bool)
            or not isinstance(self.pipeline_version, int)
            or self.pipeline_version <= 0
        ):
            raise ValueError("pipeline_version must be a positive integer")

        normalized: list[tuple[str, str]] = []
        for item in self.model_fingerprints:
            if (
                not isinstance(item, tuple)
                or len(item) != 2
                or any(not isinstance(part, str) or not part.strip() for part in item)
            ):
                raise ValueError("model_fingerprints must contain non-empty name/hash pairs")
            normalized.append((item[0], item[1]))
        if len({name for name, _ in normalized}) != len(normalized):
            raise ValueError("model_fingerprints must not contain duplicate model names")
        object.__setattr__(self, "model_fingerprints", tuple(sorted(normalized)))

    @property
    def cache_key(self) -> str:
        """Stable key for every input that can change rendered pixels."""
        payload = {
            "document_id": self.document_id,
            "source_key": self.source_key,
            "recipe": json.loads(self.recipe_json),
            "output_size": self.output_size,
            "purpose": self.purpose,
            "quality": self.quality,
            "geometry_key": self.geometry_key,
            "model_fingerprints": self.model_fingerprints,
            "pipeline_version": self.pipeline_version,
        }
        encoded = json.dumps(
            payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def belongs_to(self, document_id: str, generation: int) -> bool:
        """Return whether a worker result is still current for its document."""
        return self.document_id == document_id and self.generation == generation
