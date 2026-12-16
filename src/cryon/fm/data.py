"""Adapter from Cryon windows to the inputs and targets foundation models use.

Window files hold X (n, 30, 2) with channel 0 = displacement relative to the last input value,
divided by `scale`; y (n, 5) = change from the last value at HORIZONS steps, in mm.
Foundation models want the context in mm and, for fine-tuning, the whole future path.
Nothing here reads a value after a window's origin t0 except `future_paths`, and that only
for training windows, whose 15 future steps lie inside the training period by construction
(`windows.build_set` bounds t0 so that the last horizon stays inside the set's time range).
"""
from __future__ import annotations

import numpy as np

from ..io import Cube

HORIZONS = np.array([1, 2, 3, 8, 15])
HORIZON_IDX = HORIZONS - 1  # positions of the horizons in a 15-step forecast path
PATH_STEPS = int(HORIZONS.max())


def context_mm(d: dict) -> np.ndarray:
    """(n, 30) float32 context in mm relative to the last input value (last column = 0).

    Filled steps keep their filled values, like the LSTM input; the filled flag is not passed on.
    """
    return (d["X"][:, :, 0].astype(np.float64) * float(d["scale"])).astype(np.float32)


def to_change(path_mm: np.ndarray) -> np.ndarray:
    """(n, >=15) forecast path relative to the last value -> (n, 5) change at the five horizons."""
    if path_mm.shape[1] < PATH_STEPS:
        raise ValueError(f"path has {path_mm.shape[1]} steps, need {PATH_STEPS}")
    return path_mm[:, HORIZON_IDX]


def _rows(cube: Cube, d: dict) -> np.ndarray:
    """Cube row of every window's pixel."""
    row_of = {int(p): i for i, p in enumerate(cube.pixel_id)}
    return np.array([row_of[int(p)] for p in d["pixel_id"]], dtype=np.int64)


def future_paths(cube: Cube, d: dict, steps: int = PATH_STEPS) -> np.ndarray:
    """(n, steps) future displacement path in mm relative to d_last; NaN where filled or missing.

    For fine-tuning on TRAIN windows only. Do not call it on validation or test windows.
    """
    rows, t0 = _rows(cube, d), d["t0"].astype(np.int64)
    out = np.full((len(rows), steps), np.nan, np.float32)
    for k in range(steps):
        idx = t0 + 1 + k
        ok = idx < cube.disp.shape[1]
        r, i = rows[ok], idx[ok]
        v = cube.disp[r, i] - d["d_last"][ok]
        v = np.where(cube.filled[r, i], np.nan, v)
        out[ok, k] = v
    return out


def long_context_mm(cube: Cube, d: dict, length: int) -> np.ndarray:
    """(n, length) context of the last `length` steps up to and including t0, relative to d_last.

    Left-padded with NaN where the series is shorter than `length`. Reads only steps <= t0.
    """
    rows, t0 = _rows(cube, d), d["t0"].astype(np.int64)
    out = np.full((len(rows), length), np.nan, np.float32)
    for j in range(length):
        idx = t0 - (length - 1 - j)
        ok = idx >= 0
        out[ok, j] = cube.disp[rows[ok], idx[ok]] - d["d_last"][ok]
    return out


# ---- covariates (plan section 16.2) ----------------------------------------------------

def neigh_context_mm(d: dict) -> np.ndarray:
    """(n, 30) neighbour-annulus series in mm relative to its own last value (the `*_sp` models' input)."""
    if "Xn" not in d:
        raise SystemExit("windows have no neighbour channel Xn: rerun `python -m cryon.pipeline --stage data`")
    return (d["Xn"][:, :, 0].astype(np.float64) * float(d["scale"])).astype(np.float32)


def filled_context(d: dict) -> np.ndarray:
    """(n, 30) filled flag of the context as 0/1 floats."""
    return d["X"][:, :, 1].astype(np.float32)


def covariates(d: dict, kind: str) -> dict[str, np.ndarray]:
    """Past covariates of the 30-step context: kind 'none', 'neigh' or 'neighfill'."""
    if kind == "none":
        return {}
    out = {"neigh": neigh_context_mm(d)}
    if kind == "neighfill":
        out["filled"] = filled_context(d)
    elif kind != "neigh":
        raise ValueError(f"unknown covariate kind {kind!r}")
    return out


def future_covariates(cube: Cube, neigh: np.ndarray, d: dict, steps: int = PATH_STEPS) -> dict[str, np.ndarray]:
    """The 15 steps after t0 of both covariates, for fine-tuning series on TRAIN windows only.

    neigh: (P, G) from `windows.neighbour_series` (rows = cube rows). The neighbour path is relative to the
    neighbour value at t0 (the pixel's own value where no neighbour exists at t0, as in `windows.build_set`),
    NaN where no neighbour exists; filled = the pixel's filled flag.
    """
    rows, t0 = _rows(cube, d), d["t0"].astype(np.int64)
    base = neigh[rows, t0]
    base = np.where(np.isfinite(base), base, cube.disp[rows, t0])
    nb = np.full((len(rows), steps), np.nan, np.float32)
    fl = np.zeros((len(rows), steps), np.float32)
    for k in range(steps):
        idx = t0 + 1 + k
        ok = idx < cube.disp.shape[1]
        nb[ok, k] = neigh[rows[ok], idx[ok]] - base[ok]
        fl[ok, k] = cube.filled[rows[ok], idx[ok]]
    return {"neigh": nb, "filled": fl}
