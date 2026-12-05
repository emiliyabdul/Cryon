"""Clean raw series and resample them to a regular 12-day grid (plan step 3)."""
from __future__ import annotations

import numpy as np

from .io import Cube, RawArea, to_xy_km


def regular_grid(dates: np.ndarray, step_days: int) -> np.ndarray:
    n = int((dates[-1] - dates[0]) / np.timedelta64(1, "D")) // step_days + 1
    return dates[0] + (np.arange(n) * step_days).astype("timedelta64[D]")


def resample(disp: np.ndarray, dates: np.ndarray, grid: np.ndarray, step_days: int) -> tuple[np.ndarray, np.ndarray]:
    """Latest observation at or before each grid date; never uses a later one.

    Returns values (NaN before a pixel's first observation) and a `filled` flag
    that is True when the value is older than `step_days` or missing.
    """
    P, T = disp.shape
    valid = ~np.isnan(disp)
    last = np.maximum.accumulate(np.where(valid, np.arange(T)[None], -1), axis=1)  # (P,T)
    pos = np.searchsorted(dates, grid, side="right") - 1                            # (G,)
    idx = last[:, pos]                                                              # (P,G)
    has = idx >= 0
    safe = np.where(has, idx, 0)
    vals = np.take_along_axis(disp, safe, axis=1)
    vals[~has] = np.nan
    age = (grid[None, :] - dates[safe]) / np.timedelta64(1, "D")
    filled = ~has | (age > step_days)
    return vals.astype(np.float32), filled


def preprocess(raw: RawArea, cfg: dict, quality_threshold: float | None = None) -> tuple[Cube, list[dict], float]:
    """Apply the plan's filters in order. Returns cube, keep-count table, quality cut-off used.

    Pass the cut-off computed on area A when processing area B so both use the same value.
    """
    f = cfg["filter"]
    table = [{"step": "raw pixels", "kept": int(raw.disp.shape[0])}]
    keep = ~raw.water
    table.append({"step": "not water", "kept": int(keep.sum())})
    missing = np.isnan(raw.disp).mean(axis=1)
    keep &= missing <= f["max_missing_frac"]
    table.append({"step": f"missing <= {f['max_missing_frac']:.0%} of dates", "kept": int(keep.sum())})
    if quality_threshold is None:
        quality_threshold = float(np.quantile(raw.quality[keep], f["quality_drop_frac"]))
    keep &= raw.quality >= quality_threshold
    table.append({"step": f"quality >= {quality_threshold:.4f}", "kept": int(keep.sum())})

    idx = np.flatnonzero(keep)
    grid = regular_grid(raw.dates, cfg["step_days"])
    vals, filled = resample(raw.disp[idx], raw.dates, grid, cfg["step_days"])
    lon, lat = raw.lon[idx], raw.lat[idx]
    x, y = to_xy_km(lon, lat, float(raw.lon.min()), float(raw.lat.min()))
    cube = Cube(raw.name, grid, vals, filled, lon, lat, raw.quality[idx], x, y, idx.astype(np.int64))
    return cube, table, quality_threshold
