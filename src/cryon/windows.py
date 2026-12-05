"""Turn cleaned series into supervised windows (plan step 5).

One window per time step. Inputs: last W values of displacement relative to the
last value, plus a filled flag. Targets: change from the last value at each
horizon. Filled or missing targets are masked and never scored.

Xn (extra experiment, spatial models only): the same W steps of the mean series of
the pixel's neighbours in an annulus (windows.neigh_inner_km..neigh_outer_km),
relative to its own last value. It uses only past values (<= t0) of other pixels,
so no target information enters. The planned models read X only.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .io import Cube
from .split import SETS, Split


def max_true_run(m: np.ndarray) -> np.ndarray:
    run = np.zeros(m.shape[0], dtype=np.int32)
    best = run.copy()
    for j in range(m.shape[1]):
        run = (run + 1) * m[:, j]
        best = np.maximum(best, run)
    return best


def sample_pixels(set_id: np.ndarray, blocks: np.ndarray, max_per_block: int, seed: int) -> np.ndarray:
    """Boolean mask: at most `max_per_block` kept pixels per block (seeded, per-block stream)."""
    keep = np.zeros(len(set_id), dtype=bool)
    for b in np.unique(blocks[set_id >= 0]):
        idx = np.flatnonzero((blocks == b) & (set_id >= 0))
        if len(idx) > max_per_block:
            idx = np.random.default_rng([seed, int(b)]).choice(idx, max_per_block, replace=False)
        keep[idx] = True
    return keep


def neighbour_series(cube: Cube, inner_km: float, outer_km: float) -> np.ndarray:
    """(P, G) mean displacement of the other pixels between inner_km and outer_km; NaN where none."""
    from scipy.sparse import csr_matrix
    from scipy.spatial import cKDTree

    xy = np.column_stack([cube.x_km, cube.y_km])
    tree = cKDTree(xy)
    pairs = tree.query_pairs(outer_km, output_type="ndarray")
    d = np.linalg.norm(xy[pairs[:, 0]] - xy[pairs[:, 1]], axis=1)
    pairs = pairs[d >= inner_km]
    i = np.concatenate([pairs[:, 0], pairs[:, 1]])
    j = np.concatenate([pairs[:, 1], pairs[:, 0]])
    A = csr_matrix((np.ones(len(i), np.float64), (i, j)), shape=(len(xy), len(xy)))
    ok = np.isfinite(cube.disp)
    s = A @ np.where(ok, cube.disp, 0.0).astype(np.float64)
    n = A @ ok.astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, s / n, np.nan).astype(np.float32)


def build_set(cube: Cube, rows: np.ndarray, blocks: np.ndarray, bounds: tuple[int, int], cfg: dict,
              neigh: np.ndarray | None = None) -> dict:
    """Windows for pixels `rows` whose targets all fall inside [bounds). Channel 0 of X is in mm."""
    W, hs = cfg["window"], np.array(cfg["horizons"])
    hmax = int(hs.max())
    a, b = bounds
    t_lo, t_hi = max(W - 1, a - 1), b - 1 - hmax  # t0 range: first target >= a, last target < b
    keys = ("X", "y", "y_mask", "d_last", "t0", "pixel_id", "block_id", "lon", "lat", "quality")
    if neigh is not None:
        keys += ("Xn",)
        nb = neigh[rows]
    parts: dict[str, list] = {k: [] for k in keys}
    disp, filled = cube.disp[rows], cube.filled[rows]
    for t0 in range(t_lo, t_hi + 1):
        inp = disp[:, t0 - W + 1 : t0 + 1]
        fl = filled[:, t0 - W + 1 : t0 + 1]
        tgt = disp[:, t0 + hs]
        tmask = ~np.isnan(tgt) & ~filled[:, t0 + hs]
        ok = ~np.isnan(inp).any(1) & (max_true_run(fl) <= cfg["filter"]["max_filled_run"]) & tmask.any(1)
        if not ok.any():
            continue
        d_last = inp[ok, -1]
        parts["X"].append(np.stack([inp[ok] - d_last[:, None], fl[ok].astype(np.float32)], axis=2))
        if neigh is not None:
            nin = nb[ok, t0 - W + 1 : t0 + 1]
            nin = np.where(np.isfinite(nin), nin, inp[ok])  # no neighbours at a step: use the pixel itself
            parts["Xn"].append((nin - nin[:, -1:])[:, :, None])
        parts["y"].append(np.where(tmask[ok], tgt[ok] - d_last[:, None], 0.0))
        parts["y_mask"].append(tmask[ok])
        parts["d_last"].append(d_last)
        parts["t0"].append(np.full(ok.sum(), t0, np.int32))
        parts["pixel_id"].append(cube.pixel_id[rows][ok])
        parts["block_id"].append(blocks[rows][ok])
        for k in ("lon", "lat", "quality"):
            parts[k].append(getattr(cube, k)[rows][ok])
    if not parts["X"]:
        raise ValueError(f"no windows for bounds {bounds}")
    out = {k: np.concatenate(v) for k, v in parts.items()}
    for k in ("X", "Xn", "y", "d_last", "lon", "lat", "quality"):
        if k in out:
            out[k] = out[k].astype(np.float32)
    out["t0_date"] = cube.dates[out["t0"]]
    return out


def fit_scale(train: dict) -> float:
    """One standard deviation of the training inputs (mm), used for inputs and training targets."""
    return float(np.std(train["X"][:, :, 0]))


def apply_scale(d: dict, scale: float) -> dict:
    d = dict(d)
    d["X"] = d["X"].copy()
    d["X"][:, :, 0] /= scale
    if "Xn" in d:
        d["Xn"] = d["Xn"] / scale
    d["scale"] = np.float32(scale)
    return d


def rescale(d: dict, new_scale: float) -> dict:
    """Re-express X with another area's scale (E3 and E4 keep area A's value)."""
    out = dict(d)
    out["X"] = d["X"].copy()
    out["X"][:, :, 0] *= float(d["scale"]) / new_scale
    if "Xn" in d:
        out["Xn"] = d["Xn"] * (float(d["scale"]) / new_scale)
    out["scale"] = np.float32(new_scale)
    return out


def model_input(d: dict, model_cfg: dict) -> np.ndarray:
    """X for the planned models; X plus the neighbour channel for spatial models."""
    if not model_cfg.get("spatial"):
        return d["X"]
    if "Xn" not in d:
        raise SystemExit("windows have no neighbour channel: rerun `python -m cryon.pipeline --stage data`")
    return np.concatenate([d["X"], d["Xn"]], axis=2)


def build_area(cube: Cube, split: Split, blocks: np.ndarray, set_id: np.ndarray, cfg: dict, out_dir: Path) -> dict[str, dict]:
    keep = sample_pixels(set_id, blocks, cfg["windows"]["max_pixels_per_block"], cfg["windows"]["seed"])
    wc = cfg["windows"]
    neigh = neighbour_series(cube, wc["neigh_inner_km"], wc["neigh_outer_km"]) if wc.get("neigh_outer_km") else None
    raw = {}
    for i, name in enumerate(SETS):
        rows = np.flatnonzero(keep & (set_id == i))
        raw[name] = build_set(cube, rows, blocks, split.bounds[i], cfg, neigh)
    scale = fit_scale(raw["train"])
    out = {n: apply_scale(d, scale) for n, d in raw.items()}
    out_dir.mkdir(parents=True, exist_ok=True)
    for n, d in out.items():
        np.savez_compressed(out_dir / f"{cube.name}_{n}.npz", **d)
    return out


def load_windows(processed: Path, area: str, split: str) -> dict:
    with np.load(Path(processed) / f"{area}_{split}.npz", allow_pickle=False) as z:
        return {k: z[k] for k in z.files}
