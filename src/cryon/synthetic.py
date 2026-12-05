"""Fake InSAR areas for testing the pipeline before real data exists.

Area B differs from A in velocity scale, seasonal phase and noise, so transfer
experiments have a real domain shift to measure.
"""
from __future__ import annotations

import numpy as np

from .config import load_yaml, CONFIGS
from .io import RawArea, to_xy_km

PARAMS = {
    "A": dict(vscale=25.0, season_amp=4.0, season_phase=0.5, noise=1.0, accel=0.0),
    "B": dict(vscale=14.0, season_amp=3.0, season_phase=1.8, noise=1.4, accel=1.5),
}


def _blobs(rng, x, y, n, width_range, extent):
    f = np.zeros_like(x)
    for _ in range(n):
        cx, cy = rng.uniform(0, extent, 2)
        w = rng.uniform(*width_range)
        f += rng.choice([-1, 1]) * rng.uniform(0.4, 1.0) * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * w**2))
    return f


def make_area(name: str, seed: int, grid_n: int, spacing_km: float, n_dates: int, lon0: float, lat0: float) -> RawArea:
    p = PARAMS[name]
    rng = np.random.default_rng(seed)
    ix, iy = np.meshgrid(np.arange(grid_n), np.arange(grid_n))
    x = ix.ravel() * spacing_km
    y = iy.ravel() * spacing_km
    extent = grid_n * spacing_km
    lon = lon0 + x / (111.32 * np.cos(np.deg2rad(lat0)))
    lat = lat0 + y / 110.57

    vel = p["vscale"] * _blobs(rng, x, y, 6, (2.0, 5.0), extent)                  # mm/yr
    amp = p["season_amp"] * (1 + 0.3 * _blobs(rng, x, y, 3, (3.0, 6.0), extent))
    accel = p["accel"] * _blobs(rng, x, y, 2, (2.0, 4.0), extent)                  # mm/yr^2
    quality = np.clip(0.55 + 0.35 * _blobs(rng, x, y, 5, (3.0, 6.0), extent) + 0.1 * rng.standard_normal(x.size), 0.02, 1.0)
    water = _blobs(rng, x, y, 1, (1.5, 2.5), extent) > 0.6

    steps = rng.choice([6, 12, 12, 12, 12, 24], size=n_dates)
    days = np.cumsum(steps)
    dates = (np.datetime64("2015-01-01") + days.astype("timedelta64[D]")).astype("datetime64[D]")
    t_yr = (days - days[0]) / 365.25

    sigma = p["noise"] * (1 + 4 * (1 - quality))
    common = rng.normal(0, 1.5, n_dates)  # regional atmospheric offset
    disp = (
        vel[:, None] * t_yr[None]
        + accel[:, None] * t_yr[None] ** 2
        + amp[:, None] * np.sin(2 * np.pi * t_yr[None] + p["season_phase"])
        + sigma[:, None] * rng.standard_normal((x.size, n_dates))
        + common[None]
    )
    miss_p = 0.01 + 0.10 * (1 - quality) + np.where(rng.random(x.size) < 0.03, 0.4, 0.0)  # a few very gappy pixels
    disp[rng.random(disp.shape) < miss_p[:, None]] = np.nan
    disp[water] = np.nan
    return RawArea(name, dates, disp.astype(np.float32), lon, lat, quality.astype(np.float32), water)


def make_synthetic(raw_dir, cfg_path=CONFIGS / "synthetic.yaml") -> dict[str, RawArea]:
    cfg = load_yaml(cfg_path)
    areas = load_yaml(CONFIGS / "areas.yaml")["areas"]
    out = {}
    for i, name in enumerate(("A", "B")):
        w, s, e, n = areas[name]["bbox"]
        # centre the grid in the bbox so the fake pixels sit over the named study area
        half_km = cfg["grid"][0] * cfg["spacing_km"] / 2
        lat_c = (s + n) / 2
        lon0 = (w + e) / 2 - half_km / (111.32 * np.cos(np.deg2rad(lat_c)))
        lat0 = lat_c - half_km / 110.57
        area = make_area(name, cfg["seed"] + i, cfg["grid"][0], cfg["spacing_km"], cfg["n_dates"], lon0, lat0)
        area.save(raw_dir / f"{name}.npz")
        out[name] = area
    return out
