"""Spatial block split with a buffer, plus a time cut (plan step 4)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

SETS = ("train", "val", "test")


def block_ids(x_km: np.ndarray, y_km: np.ndarray, block_km: float) -> np.ndarray:
    ix = np.floor(x_km / block_km).astype(np.int64)
    iy = np.floor(y_km / block_km).astype(np.int64)
    return ix * 100_000 + iy


def assign_blocks(blocks: np.ndarray, fracs: list[float], seed: int) -> dict[int, int]:
    """Random block -> set (0 train, 1 val, 2 test); every set gets at least one block."""
    uniq = np.unique(blocks)
    perm = np.random.default_rng(seed).permutation(uniq)
    n = len(perm)
    n_val = max(1, round(fracs[1] * n))
    n_test = max(1, round(fracs[2] * n))
    n_train = n - n_val - n_test
    if n_train < 1:
        raise ValueError(f"too few blocks ({n}) to split")
    sets = np.array([0] * n_train + [1] * n_val + [2] * n_test)
    return {int(b): int(s) for b, s in zip(perm, sets)}


def pixel_sets(x_km, y_km, blocks, block_set: dict[int, int], buffer_km: float) -> np.ndarray:
    """Set per pixel; -1 for pixels within `buffer_km` of a pixel in another set."""
    sets = np.array([block_set[int(b)] for b in blocks])
    xy = np.column_stack([x_km, y_km])
    out = sets.copy()
    for s in np.unique(sets):
        other = sets != s
        if not other.any():
            continue
        d, _ = cKDTree(xy[other]).query(xy[sets == s], distance_upper_bound=buffer_km)
        out[np.flatnonzero(sets == s)[np.isfinite(d)]] = -1
    return out


def time_bounds(n_steps: int, fracs: list[float]) -> list[tuple[int, int]]:
    """[start, end) step indices for train / val / test."""
    t1 = int(round(fracs[0] * n_steps))
    t2 = int(round((fracs[0] + fracs[1]) * n_steps))
    return [(0, t1), (t1, t2), (t2, n_steps)]


@dataclass
class Split:
    area: str
    block_km: float
    seed: int
    buffer_km: float
    block_set: dict[int, int]
    bounds: list[tuple[int, int]]

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps({
            "area": self.area, "block_km": self.block_km, "seed": self.seed, "buffer_km": self.buffer_km,
            "time_bounds": self.bounds, "block_set": {str(k): v for k, v in sorted(self.block_set.items())},
        }, indent=1))

    @classmethod
    def load(cls, path: Path) -> "Split":
        d = json.loads(Path(path).read_text())
        return cls(d["area"], d["block_km"], d["seed"], d["buffer_km"],
                   {int(k): v for k, v in d["block_set"].items()}, [tuple(b) for b in d["time_bounds"]])


def make_split(area: str, cube, cfg: dict, block_km: float | None = None) -> tuple[Split, np.ndarray, np.ndarray]:
    """Returns the split, per-pixel block id and per-pixel set id (-1 = dropped by buffer)."""
    s = cfg["split"]
    bkm = float(block_km or s["block_km"])
    blocks = block_ids(cube.x_km, cube.y_km, bkm)
    block_set = assign_blocks(blocks, s["block_fracs"], s["seed"])
    split = Split(area, bkm, s["seed"], s["buffer_km"], block_set, time_bounds(len(cube.dates), s["time_fracs"]))
    return split, blocks, pixel_sets(cube.x_km, cube.y_km, blocks, block_set, s["buffer_km"])
