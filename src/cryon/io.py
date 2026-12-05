"""Containers for raw and cleaned deformation data, plus file manifest helpers."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np


def to_xy_km(lon: np.ndarray, lat: np.ndarray, lon0: float, lat0: float) -> tuple[np.ndarray, np.ndarray]:
    """Equirectangular projection to km, good enough at area scale."""
    x = (lon - lon0) * 111.32 * np.cos(np.deg2rad(lat0))
    y = (lat - lat0) * 110.57
    return x, y


def _save(obj, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {f.name: getattr(obj, f.name) for f in fields(obj) if f.name != "name"}
    np.savez_compressed(path, name=np.array(obj.name), **arrays)


def _load(cls, path: Path):
    with np.load(path, allow_pickle=False) as z:
        kw = {f.name: z[f.name] for f in fields(cls) if f.name != "name"}
        return cls(name=str(z["name"]), **kw)


@dataclass
class RawArea:
    """Time series as delivered: irregular dates, NaN where missing."""

    name: str
    dates: np.ndarray    # (T,) datetime64[D]
    disp: np.ndarray     # (P, T) float32, mm along line of sight, NaN = missing
    lon: np.ndarray      # (P,)
    lat: np.ndarray      # (P,)
    quality: np.ndarray  # (P,) float, higher = better
    water: np.ndarray    # (P,) bool

    def save(self, path) -> None:
        _save(self, Path(path))

    @classmethod
    def load(cls, path) -> "RawArea":
        return _load(cls, Path(path))


@dataclass
class Cube:
    """Cleaned series on the regular grid. `filled` marks carried-forward values."""

    name: str
    dates: np.ndarray    # (G,) datetime64[D], regular step
    disp: np.ndarray     # (P, G) float32 mm, NaN = no value yet
    filled: np.ndarray   # (P, G) bool
    lon: np.ndarray
    lat: np.ndarray
    quality: np.ndarray
    x_km: np.ndarray
    y_km: np.ndarray
    pixel_id: np.ndarray  # (P,) int64, index into the raw area

    def save(self, path) -> None:
        _save(self, Path(path))

    @classmethod
    def load(cls, path) -> "Cube":
        return _load(cls, Path(path))

    def subset(self, idx: np.ndarray) -> "Cube":
        kw = {f.name: getattr(self, f.name)[idx] for f in fields(self) if f.name not in ("name", "dates")}
        return Cube(name=self.name, dates=self.dates, **kw)


def load_flatsim(path) -> RawArea:
    """Read a FLATSIM product into a RawArea.

    Not implemented: the file layout, variable names, units and sign convention
    must be read from the real files after the GEODES download (plan step 1).
    """
    raise NotImplementedError("write after inspecting the real FLATSIM files")


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_manifest(files: list[Path], out: Path, product_id: str, version: str, licence: str) -> dict:
    manifest = {
        "product_id": product_id,
        "version": version,
        "licence": licence,
        "files": [{"path": str(p), "bytes": Path(p).stat().st_size, "sha256": sha256(p)} for p in files],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2))
    return manifest
