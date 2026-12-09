"""Shared helpers for the foundation-model runs: paths, metrics JSON, test guard, cost.

Metrics JSONs have exactly the keys of `evaluate.evaluate_run` (so the existing aggregation and
bootstrap code reads them), plus `coverage_80` (quantile models) and `cost` (time, memory).
They go to <run root>/results/metrics/fm/, never next to the locked original results.
"""
from __future__ import annotations

import json
import time
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from .. import windows as W
from ..config import Paths, run_name
from ..evaluate import block_stats, mae_by_quality, summarize
from ..io import Cube
from ..train import select

AREAS = ("A", "B")
SMOKE = False  # set by `--limit`: smoke runs write to metrics/fm_smoke and checkpoints/fm_smoke
OWN_EXP = {"A": "E1", "B": "E2"}  # experiment scored on an area's own data


def fm_dir(paths: Paths) -> Path:
    d = paths.metrics / ("fm_smoke" if SMOKE else "fm")
    d.mkdir(parents=True, exist_ok=True)
    return d


def ckpt_dir(paths: Paths) -> Path:
    return paths.checkpoints / ("fm_smoke" if SMOKE else "fm")


def guard(split: str, final: bool) -> None:
    if split == "test" and not final:
        raise SystemExit("test split is scored once with frozen settings: pass --final")


@lru_cache(maxsize=8)
def _load_file(paths: Paths, area: str, split: str) -> dict:
    """Window file, read once per process (a job runs many models on the same files). Never mutated."""
    return W.load_windows(paths.processed, area, split)


def load(paths: Paths, area: str, split: str, limit: int | None = None) -> dict:
    """Window file of one area and split; `limit` keeps a seeded random subset (smoke runs)."""
    d = dict(_load_file(paths, area, split))
    if limit and limit < len(d["X"]):
        keep = np.zeros(len(d["X"]), bool)
        keep[np.random.default_rng(0).choice(len(keep), limit, replace=False)] = True
        d = select(d, keep)
    return d


def subsample(d: dict, n: int, seed: int) -> dict:
    if n >= len(d["X"]):
        return d
    keep = np.zeros(len(d["X"]), bool)
    keep[np.random.default_rng(seed).choice(len(keep), n, replace=False)] = True
    return select(d, keep)


@lru_cache(maxsize=2)
def cube(paths: Paths, area: str) -> Cube:
    """Preprocessed cube, read once per process (decompressing it takes minutes). Never mutated."""
    return Cube.load(paths.processed / f"cube_{area}.npz")


def coverage(lo: np.ndarray, hi: np.ndarray, d: dict) -> list[float]:
    """Share of scored targets inside [lo, hi], per horizon."""
    m = d["y_mask"]
    inside = (d["y"] >= lo) & (d["y"] <= hi) & m
    return (inside.sum(0) / np.maximum(m.sum(0), 1)).tolist()


def mae_by_motion(pred: np.ndarray, d: dict, bins: int = 3) -> list[dict]:
    """MAE h1-3 in tertiles of the context's absolute change over its 30 steps (mm)."""
    from .data import context_mm
    motion = np.abs(context_mm(d)[:, 0])
    edges = np.quantile(motion, np.linspace(0, 1, bins + 1))
    which = np.clip(np.searchsorted(edges, motion, side="right") - 1, 0, bins - 1)
    err = np.abs(pred - d["y"])[:, :3]
    out = []
    for i in range(bins):
        s = (which == i)[:, None] & d["y_mask"][:, :3]
        out.append({"motion_lo_mm": float(edges[i]), "motion_hi_mm": float(edges[i + 1]),
                    "mae_main": float(err[s].mean()) if s.any() else None})
    return out


def write_metrics(paths: Paths, exp: str, model: str, seed: int, split: str, test_area: str,
                  pred: np.ndarray, d: dict, extra: dict | None = None) -> dict:
    """Score (n, 5) mm predictions on windows `d` and write <EXP>_<model>_s<seed>_<split>.json."""
    stats = block_stats(pred, d)
    name = run_name(exp, model, seed)
    res = {"run": name, "exp": exp, "model": model, "seed": seed, "split": split, "test_area": test_area,
           "n_windows": len(d["X"]), "scale": float(d["scale"]), **summarize(stats),
           "mae_by_quality": mae_by_quality(pred, d), "mae_by_motion": mae_by_motion(pred, d), **stats,
           **(extra or {})}
    (fm_dir(paths) / f"{name}_{split}.json").write_text(json.dumps(res))
    np.savez(fm_dir(paths) / f"{name}_{split}_pred.npz", pred=pred.astype(np.float32),
             pixel_id=d["pixel_id"], t0=d["t0"])  # for ensembles and slices without the GPU (gitignored)
    print(f"{name} {split}: MAE h1-3 {res['mae_main']:.3f} mm on {len(d['X'])} windows", flush=True)
    return res


def done(paths: Paths, exp: str, model: str, seed: int, split: str) -> bool:
    return (fm_dir(paths) / f"{run_name(exp, model, seed)}_{split}.json").exists()


@contextmanager
def cost(store: dict, key: str, n: int | None = None):
    """Record wall time (s), time per 1 000 windows and peak GPU memory (GB) of a block in store[key]."""
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t = time.time()
    yield
    s = time.time() - t
    out = {"seconds": round(s, 1)}
    if n:
        out["seconds_per_1000"] = round(1000 * s / n, 3)
    if torch.cuda.is_available():
        out["peak_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    store[key] = out
