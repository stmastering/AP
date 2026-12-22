from __future__ import annotations

import os
import re
import sys
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


def _bundled_lut_root() -> Path:
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS) / "presets" / "luts"
    return Path(__file__).resolve().parents[2] / "presets" / "luts"

def _application_lut_root() -> Path:
    """Writable LUT folder beside the portable app; repository presets in development."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent / "presets" / "luts"
    return Path(__file__).resolve().parents[2] / "presets" / "luts"


def _legacy_user_lut_root() -> Path:
    if sys.platform == "win32":
        base = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    return base / "HumanPro" / "luts"


def _lut_paths() -> list[Path]:
    roots = (_bundled_lut_root(), _application_lut_root(), _legacy_user_lut_root())
    found: dict[str, Path] = {}
    for root in roots:
        if root.is_dir():
            for path in root.rglob("*.cube"):
                found.setdefault(path.stem.casefold(), path)
    return list(found.values())

def list_lut_groups() -> list[tuple[str, list[tuple[str, str]]]]:
    groups: dict[str, list[tuple[str, str]]] = {
        "Film & Mono": [], "Wedding": [], "Отдельные пресеты": []
    }
    for path in _lut_paths():
        stem = path.stem.casefold()
        folder = path.parent.name.casefold()
        if folder in {"film_mono", "film-and-mono"} or any(x in stem for x in ("stock", "portrait_400", "reversal", "expired", "home_movie", "mono_")):
            group = "Film & Mono"
        elif folder == "wedding" or "wedding" in stem or stem.startswith("daedal_"):
            group = "Wedding"
        else:
            group = "Отдельные пресеты"
        label = re.sub(r"[_-]+", " ", path.stem).strip().title()
        groups[group].append((path.stem, label))
    return [(name, sorted(items, key=lambda item: item[1].casefold())) for name, items in groups.items() if items]


def list_lut_presets() -> list[tuple[str, str]]:
    return [item for _, items in list_lut_groups() for item in items]

@lru_cache(maxsize=64)
def _load_cube(path_text: str):
    path = Path(path_text)
    size = None
    dmin = np.zeros(3, dtype=np.float32)
    dmax = np.ones(3, dtype=np.float32)
    rows = []
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        p = line.split()
        key = p[0].upper()
        if key == "TITLE":
            continue
        if key == "LUT_1D_SIZE":
            raise ValueError(f"{path.name}: 1D LUTs are unsupported; use a 3D .cube LUT")
        if key == "LUT_3D_SIZE":
            if len(p) != 2:
                raise ValueError(f"{path.name}: invalid LUT_3D_SIZE")
            size = int(p[1])
            if not 2 <= size <= 256:
                raise ValueError(f"{path.name}: unsupported LUT size {size}")
        elif key in ("DOMAIN_MIN", "DOMAIN_MAX"):
            if len(p) != 4:
                raise ValueError(f"{path.name}: invalid {key}")
            (dmin if key == "DOMAIN_MIN" else dmax)[:] = [float(x) for x in p[1:]]
        else:
            if len(p) != 3:
                raise ValueError(f"{path.name}: invalid LUT data row")
            rows.append(tuple(float(x) for x in p))
    if size is None:
        raise ValueError(f"{path.name}: missing LUT_3D_SIZE")
    if np.any(dmax <= dmin) or len(rows) != size ** 3:
        raise ValueError(f"{path.name}: invalid domain or LUT entry count")
    table = np.asarray(rows, dtype=np.float32)
    if not np.isfinite(table).all():
        raise ValueError(f"{path.name}: non-finite LUT values")
    table = table.reshape((size, size, size, 3))
    table.setflags(write=False)
    return table, dmin, dmax

def import_lut(source: str | Path) -> str:
    """Validate and copy a user .cube LUT beside the application executable."""
    import shutil
    source_path = Path(source)
    if source_path.suffix.lower() != ".cube" or not source_path.is_file():
        raise ValueError("Выберите существующий файл формата .cube")
    _load_cube(str(source_path.resolve()))
    target_root = _application_lut_root()
    target_root.mkdir(parents=True, exist_ok=True)
    target = target_root / source_path.name
    if target.exists():
        stem, suffix = source_path.stem, source_path.suffix
        index = 2
        while (target_root / f"{stem} ({index}){suffix}").exists():
            index += 1
        target = target_root / f"{stem} ({index}){suffix}"
    shutil.copy2(source_path, target)
    _load_cube.cache_clear()
    return target.stem

def apply_lut(image: np.ndarray, lut_id: str | None, strength: int = 100, mode: str = "normal") -> np.ndarray:
    """Apply a 3D .cube LUT to BGR uint8 pixels at 0–100 percent strength."""
    if not lut_id:
        return image
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("LUT expects an 8-bit, three-channel BGR image")
    if Path(lut_id).name != lut_id:
        raise ValueError("Invalid LUT identifier")
    matches = [p for p in _lut_paths() if p.stem.casefold() == lut_id.casefold()]
    if not matches:
        raise FileNotFoundError(f"LUT preset is missing: {lut_id}.cube")
    path = matches[0]
    lut, dmin, dmax = _load_cube(str(path.resolve()))
    rgb = image[..., ::-1].astype(np.float32) / 255.0
    pos = np.clip((rgb - dmin) / (dmax - dmin), 0, 1) * (lut.shape[0] - 1)
    lo = np.floor(pos).astype(np.int32)
    hi = np.minimum(lo + 1, lut.shape[0] - 1)
    f = pos - lo
    r0,g0,b0 = lo[...,0],lo[...,1],lo[...,2]
    r1,g1,b1 = hi[...,0],hi[...,1],hi[...,2]
    fr,fg,fb = f[...,0:1],f[...,1:2],f[...,2:3]
    c000,c100 = lut[b0,g0,r0],lut[b0,g0,r1]
    c010,c110 = lut[b0,g1,r0],lut[b0,g1,r1]
    c001,c101 = lut[b1,g0,r0],lut[b1,g0,r1]
    c011,c111 = lut[b1,g1,r0],lut[b1,g1,r1]
    c00,c10 = c000*(1-fr)+c100*fr,c010*(1-fr)+c110*fr
    c01,c11 = c001*(1-fr)+c101*fr,c011*(1-fr)+c111*fr
    c0,c1 = c00*(1-fg)+c10*fg,c01*(1-fg)+c11*fg
    out = c0*(1-fb)+c1*fb
    mode = (mode or "normal").strip().casefold().replace("-", "_").replace(" ", "_")
    if mode == "normal":
        blended = out
    elif mode == "soft_light":
        base, blend = rgb, out
        low = base - (1.0 - 2.0 * blend) * base * (1.0 - base)
        d = np.where(base <= 0.25, ((16.0 * base - 12.0) * base + 4.0) * base, np.sqrt(base))
        high = base + (2.0 * blend - 1.0) * (d - base)
        blended = np.where(blend <= 0.5, low, high)
    elif mode in {"color", "luminosity"}:
        base_hls = cv2.cvtColor(image, cv2.COLOR_BGR2HLS).astype(np.float32) / 255.0
        lut_bgr = np.clip(np.rint(out[..., ::-1] * 255.0), 0, 255).astype(np.uint8)
        lut_hls = cv2.cvtColor(lut_bgr, cv2.COLOR_BGR2HLS).astype(np.float32) / 255.0
        mixed_hls = base_hls.copy()
        if mode == "color":
            mixed_hls[..., 0] = lut_hls[..., 0]
            mixed_hls[..., 2] = lut_hls[..., 2]
        else:
            mixed_hls[..., 1] = lut_hls[..., 1]
        blended = cv2.cvtColor(np.clip(np.rint(mixed_hls * 255.0), 0, 255).astype(np.uint8), cv2.COLOR_HLS2BGR)[..., ::-1].astype(np.float32) / 255.0
    else:
        raise ValueError(f"Unsupported LUT blend mode: {mode}")
    amount = float(np.clip(strength, 0, 100)) / 100.0
    mixed = rgb + (blended - rgb) * amount
    return np.clip(np.rint(mixed*255),0,255).astype(np.uint8)[...,::-1].copy()
