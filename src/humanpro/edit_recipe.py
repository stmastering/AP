from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any


RECIPE_VERSION = 1
LUT_MODES = frozenset({"normal", "soft_light", "color"})


@dataclass(frozen=True, slots=True)
class EditRecipe:
    """Versioned, non-destructive edit settings independent of source pixels.

    The recipe stores user intent only. Rendering engines remain responsible for
    applying these values to the immutable source image at preview/export quality.
    """

    retouch_enabled: bool = False
    retouch_strength: int = 50
    lut_id: str | None = None
    lut_strength: int = 100
    lut_mode: str = "normal"
    temperature: int = 0
    tint: int = 0
    face_temperature: int = 0
    noise_luminance: int = 0
    noise_color: int = 0
    sharpen_amount: int = 0
    version: int = RECIPE_VERSION

    def __post_init__(self) -> None:
        if isinstance(self.version, bool) or not isinstance(self.version, int):
            raise ValueError("version must be an integer")  # noqa: TRY004 - keep recipe validation errors uniform
        if self.version != RECIPE_VERSION:
            raise ValueError(f"Unsupported edit recipe version: {self.version}")
        _bounded_int("retouch_strength", self.retouch_strength, 0, 100)
        _bounded_int("lut_strength", self.lut_strength, 0, 100)
        _bounded_int("temperature", self.temperature, -100, 100)
        _bounded_int("tint", self.tint, -100, 100)
        _bounded_int("face_temperature", self.face_temperature, -100, 100)
        _bounded_int("noise_luminance", self.noise_luminance, 0, 100)
        _bounded_int("noise_color", self.noise_color, 0, 100)
        _bounded_int("sharpen_amount", self.sharpen_amount, 0, 100)
        if not isinstance(self.lut_mode, str) or self.lut_mode not in LUT_MODES:
            raise ValueError(f"Unsupported LUT blend mode: {self.lut_mode}")
        if self.lut_id is not None and (
            not isinstance(self.lut_id, str) or not self.lut_id.strip()
        ):
            raise ValueError("lut_id must be a non-empty string or None")
        if not isinstance(self.retouch_enabled, bool):
            raise ValueError("retouch_enabled must be a boolean")  # noqa: TRY004 - keep recipe validation errors uniform

    def to_dict(self) -> dict[str, object]:
        """Return the validated settings as a plain mapping for app persistence."""
        return asdict(self)

    def to_json(self) -> str:
        """Serialize deterministically for sidecars, history and cache keys."""
        return json.dumps(asdict(self), ensure_ascii=False, sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_settings(cls, settings: Mapping[str, object]) -> EditRecipe:
        """Build a validated immutable snapshot from persisted per-photo settings.

        QSettings data is external persisted state, not trusted constructor input.
        Validate values instead of coercing strings, floats, or truthy objects:
        malformed settings must not silently change the user's edit.
        Defaults intentionally match the editor controls for older photos that
        predate a particular adjustment.
        """
        retouch_enabled = settings.get("retouch_enabled", False)
        if not isinstance(retouch_enabled, bool):
            raise TypeError("retouch_enabled must be a boolean")

        lut_id = settings.get("lut_id")
        if lut_id is not None:
            if not isinstance(lut_id, str):
                raise TypeError("lut_id must be a string or None")
            if not lut_id.strip():
                raise ValueError("lut_id must be a non-empty string or None")

        lut_mode = settings.get("lut_mode", "normal")
        if not isinstance(lut_mode, str):
            raise TypeError("lut_mode must be a string")
        if lut_mode not in LUT_MODES:
            raise ValueError(f"Unsupported LUT blend mode: {lut_mode}")

        return cls(
            retouch_enabled=retouch_enabled,
            retouch_strength=settings.get("retouch_strength", 65),
            lut_id=lut_id,
            lut_strength=settings.get("lut_strength", 0),
            lut_mode=lut_mode,
            temperature=settings.get("temperature", 0),
            tint=settings.get("tint", 0),
            face_temperature=settings.get("face_temperature", 0),
            noise_luminance=settings.get("noise_luminance", 0),
            noise_color=settings.get("noise_color", 0),
            sharpen_amount=settings.get("sharpen_amount", 0),
            version=settings.get("version", RECIPE_VERSION),
        )

    @classmethod
    def from_settings_sanitized(cls, settings: Mapping[str, object]) -> EditRecipe:
        """Recover persisted settings field by field without losing valid edits.

        The strict from_settings() API remains useful at trust boundaries such as
        batch snapshot creation. UI restoration instead uses this recovery path:
        malformed legacy or externally modified values fall back independently
        to the established per-photo defaults.
        """
        defaults = cls.from_settings({}).to_dict()
        sanitized: dict[str, object] = {}
        for name, default in defaults.items():
            value = settings.get(name, default)
            try:
                cls.from_settings({**defaults, name: value})
            except (TypeError, ValueError):
                value = default
            sanitized[name] = value
        return cls.from_settings(sanitized)

    @classmethod
    def from_json(cls, payload: str) -> EditRecipe:
        try:
            data: Any = json.loads(payload)
        except (TypeError, json.JSONDecodeError) as exc:
            raise ValueError("Invalid edit recipe JSON") from exc
        if not isinstance(data, dict):
            raise ValueError("Edit recipe must be a JSON object")  # noqa: TRY004 - malformed payload is a value error
        expected = {
            "version", "retouch_enabled", "retouch_strength", "lut_id",
            "lut_strength", "lut_mode", "temperature", "tint", "face_temperature",
            "noise_luminance", "noise_color", "sharpen_amount",
        }
        unknown = set(data) - expected
        if unknown:
            raise ValueError(f"Unknown edit recipe fields: {', '.join(sorted(unknown))}")
        try:
            return cls(**data)
        except TypeError as exc:
            raise ValueError("Edit recipe is missing required or contains invalid fields") from exc


def _bounded_int(name: str, value: int, minimum: int, maximum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")  # noqa: TRY004 - keep recipe validation errors uniform
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}")
