from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any


RECIPE_VERSION = 1
LUT_MODES = frozenset({"normal", "soft_light", "color"})
TONE_MAPPERS = frozenset({"basic", "agx"})
CURVE_CHANNELS = ("master", "red", "green", "blue")
IDENTITY_CURVE = ((0.0, 0.0), (1.0, 1.0))


@dataclass(frozen=True, slots=True)
class EditRecipe:
    """Versioned, non-destructive edit settings independent of source pixels."""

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
    exposure: float = 0.0
    tone_mapper: str = "agx"
    curves: Mapping[str, object] | None = None
    version: int = RECIPE_VERSION

    def __post_init__(self) -> None:
        if isinstance(self.version, bool) or not isinstance(self.version, int):
            raise ValueError("version must be an integer")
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
        if isinstance(self.exposure, bool) or not isinstance(self.exposure, (int, float)):
            raise ValueError("exposure must be a number")
        if not math.isfinite(float(self.exposure)) or not -5.0 <= float(self.exposure) <= 5.0:
            raise ValueError("exposure must be between -5 and 5 EV")
        object.__setattr__(self, "exposure", float(self.exposure))
        if not isinstance(self.tone_mapper, str) or self.tone_mapper not in TONE_MAPPERS:
            raise ValueError(f"Unsupported tone mapper: {self.tone_mapper}")
        if not isinstance(self.lut_mode, str) or self.lut_mode not in LUT_MODES:
            raise ValueError(f"Unsupported LUT blend mode: {self.lut_mode}")
        if self.lut_id is not None and (
            not isinstance(self.lut_id, str) or not self.lut_id.strip()
        ):
            raise ValueError("lut_id must be a non-empty string or None")
        if not isinstance(self.retouch_enabled, bool):
            raise ValueError("retouch_enabled must be a boolean")
        object.__setattr__(self, "curves", _normalise_curves(self.curves))

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_settings(cls, settings: Mapping[str, object]) -> EditRecipe:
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
            exposure=settings.get("exposure", 0.0),
            tone_mapper=settings.get("tone_mapper", "agx"),
            curves=settings.get("curves"),
            version=settings.get("version", RECIPE_VERSION),
        )

    @classmethod
    def from_settings_sanitized(cls, settings: Mapping[str, object]) -> EditRecipe:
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
            raise ValueError("Edit recipe must be a JSON object")
        expected = {
            "version", "retouch_enabled", "retouch_strength", "lut_id",
            "lut_strength", "lut_mode", "temperature", "tint", "face_temperature",
            "noise_luminance", "noise_color", "sharpen_amount", "exposure",
            "tone_mapper", "curves",
        }
        unknown = set(data) - expected
        if unknown:
            raise ValueError(f"Unknown edit recipe fields: {', '.join(sorted(unknown))}")
        try:
            return cls(**data)
        except TypeError as exc:
            raise ValueError("Edit recipe is missing required or contains invalid fields") from exc


def _normalise_curves(value: object) -> dict[str, tuple[tuple[float, float], ...]]:
    if value is None:
        value = {}
    if not isinstance(value, Mapping):
        raise ValueError("curves must be an object")
    result = {}
    for channel in CURVE_CHANNELS:
        points = value.get(channel, IDENTITY_CURVE)
        if not isinstance(points, (list, tuple)) or not 2 <= len(points) <= 32:
            raise ValueError(f"{channel} curve must contain 2 to 32 points")
        parsed = []
        previous_x = -1.0
        for point in points:
            if not isinstance(point, (list, tuple)) or len(point) != 2:
                raise ValueError(f"{channel} curve points must be [x, y] pairs")
            x, y = point
            if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in (x, y)):
                raise ValueError(f"{channel} curve coordinates must be numbers")
            x, y = float(x), float(y)
            if not math.isfinite(x) or not math.isfinite(y) or not 0 <= x <= 1 or not 0 <= y <= 1:
                raise ValueError(f"{channel} curve coordinates must be between 0 and 1")
            if x <= previous_x:
                raise ValueError(f"{channel} curve x coordinates must increase")
            parsed.append((x, y))
            previous_x = x
        if parsed[0][0] != 0.0 or parsed[-1][0] != 1.0:
            raise ValueError(f"{channel} curve must have endpoints at 0 and 1")
        result[channel] = tuple(parsed)
    return result


def _bounded_int(name: str, value: int, minimum: int, maximum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}")
