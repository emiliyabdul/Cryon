"""Post-hoc robustness of the locked test claims (review after test scoring).

    python -m cryon.robustness --final                   # v1 (repo root)
    CRYON_RUN=v2 python -m cryon.robustness --final      # v2
    python -m cryon.robustness --synthetic --final --seeds 0

Reloads the locked best.pt checkpoints and the locked baselines and scores the same test
windows again. Nothing is trained or retuned, and claims.json is not touched. Two checks:

1. Intervals. The locked intervals resample test blocks only. The test period has few
   forecast origins (dates), and errors on one date are shared across blocks (atmosphere),
   so here dates are resampled as well: a moving-block bootstrap over origins (targets of
   neighbouring origins overlap) crossed with a bootstrap over blocks.
2. Baseline. Skill against every locked baseline family, and against a wider grid
   (longer means, stronger ridge, exponential smoothing), still chosen on validation.

The script stops if it does not reproduce the locked test MAEs. Output:
results/metrics/robustness.json and robustness.md of the run.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from . import baselines as B
from . import windows as W
from .config import Paths, get_paths
from .evaluate import MAIN, _guard, run_predictions

N_BOOT = 2000
DATE_BLOCK = 3  # origins per moving block: h1-3 targets of neighbouring origins overlap
TOL = 1e-4      # relative, locked vs recomputed MAE
AREA_EXP = {"A": "E1", "B": "E2"}
WIDE_PARAMS = {
    "persistence": [None],
    "linear": [6, 15, 30],                       # 30 = whole input window
    "mean": [3, 6, 12, 18, 24, 30],
    "ridge": [0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0],
    "ses": [0.05, 0.1, 0.2, 0.3, 0.5, 0.7],
    "trend_seasonal": [None],
}


def cell_sums(pred: np.ndarray, d: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Absolute-error sums and counts over horizons 1-3 per (origin, block): (D, K) each."""
    origins, oi = np.unique(d["t0"], return_inverse=True)
    blocks, bi = np.unique(d["block_id"], return_inverse=True)
    m = d["y_mask"][:, MAIN]
    err = (np.abs(pred - d["y"])[:, MAIN] * m).sum(1)
    a = np.zeros((len(origins), len(blocks)))
    c = np.zeros_like(a)
    np.add.at(a, (oi, bi), err)
    np.add.at(c, (oi, bi), m.sum(1))
    return a, c, origins, blocks


def date_weights(n: int, size: int, rng: np.random.Generator, length: int = DATE_BLOCK) -> np.ndarray:
    """Moving-block bootstrap counts over n ordered origins: (size, n)."""
    length = min(length, n)
    k = -(-n // length)
    starts = rng.integers(0, n - length + 1, size=(size, k))
    idx = (starts[:, :, None] + np.arange(length)).reshape(size, -1)[:, :n]
    return np.stack([np.bincount(r, minlength=n) for r in idx]).astype(float)


def block_weights(n: int, size: int, rng: np.random.Generator) -> np.ndarray:
    return rng.multinomial(n, np.full(n, 1 / n), size=size).astype(float)


def mae_draws(a: np.ndarray, c: np.ndarray, wd: np.ndarray, wb: np.ndarray) -> np.ndarray:
    """MAE per draw, averaged over seeds. a: (S, D, K) or (D, K); c: (D, K); wd: (N, D); wb: (N, K)."""
    a = a[None] if a.ndim == 2 else a
    num = np.einsum("nd,sdk,nk->ns", wd, a, wb)
    den = np.einsum("nd,dk,nk->n", wd, c, wb)
    return (num / den[:, None]).mean(1)


def skill_summary(a_model: np.ndarray, a_base: np.ndarray, c: np.ndarray, weights: dict) -> dict:
    point = 1 - (a_model.sum((1, 2)) / c.sum()).mean() / (a_base.sum() / c.sum())
    out = {"skill": float(point)}
    for name, (wd, wb) in weights.items():
        s = 1 - mae_draws(a_model, c, wd, wb) / mae_draws(a_base, c, wd, wb)
        lo, hi = np.percentile(s, [2.5, 97.5])
        out[f"ci95_{name}"] = [float(lo), float(hi)]
        out[f"excludes_0_{name}"] = bool(lo > 0 or hi < 0)
    return out


def _close(x: float, ref: float) -> bool:
    return abs(x - ref) <= TOL * max(abs(ref), 1e-9)


def _baseline_cells(res: dict, test: dict) -> dict:
    return {f: cell_sums(res[f]["preds"]["test"], test) for f in res if not f.startswith("_")}


def area_report(area: str, paths: Paths, models: list[str], seeds: list[int], device: str, rng) -> dict:
    exp = AREA_EXP[area]
    tr, va, te = (W.load_windows(paths.processed, area, s) for s in ("train", "val", "test"))
    locked = json.loads((paths.metrics / f"baselines_{area}.json").read_text())

    res_locked = B.run_baselines(tr, va, te)
    best = res_locked["_best"]
    if best != locked["best"]:
        raise SystemExit(f"{area}: refit picks baseline {best}, locked file says {locked['best']}")
    base_cells = _baseline_cells(res_locked, te)
    a0, c, origins, blocks = base_cells[best]
    ref = locked["families"][best]["test"]["mae_main"]
    if not _close(a0.sum() / c.sum(), ref):
        raise SystemExit(f"{area}: baseline {best} MAE {a0.sum() / c.sum():.6f} != locked {ref:.6f}")

    res_wide = B.run_baselines(tr, va, te, params=WIDE_PARAMS)
    wide_cells = _baseline_cells(res_wide, te)
    wide_best = res_wide["_best"]

    n = N_BOOT
    wd, wb = date_weights(len(origins), n, rng), block_weights(len(blocks), n, rng)
    ones_d, ones_b = np.ones((n, len(origins))), np.ones((n, len(blocks)))
    weights = {"blocks_only": (ones_d, wb), "dates_only": (wd, ones_b), "dates_and_blocks": (wd, wb)}

    def mae(cells):
        return float(cells[0].sum() / cells[1].sum())

    out = {
        "exp": exp,
        "n_origins": int(len(origins)),
        "n_test_blocks": int(len(blocks)),
        "origin_dates": [str(x)[:10] for x in np.unique(te["t0_date"])] if "t0_date" in te else None,
        "baselines_locked": {f: {"param": res_locked[f]["param"], "val_mae": float(res_locked[f]["val_mae"]),
                                 "test_mae": mae(base_cells[f])} for f in B.PARAMS},
        "baseline_locked_best": best,
        "baselines_wide": {f: {"param": res_wide[f]["param"], "val_mae": float(res_wide[f]["val_mae"]),
                               "test_mae": mae(wide_cells[f])} for f in WIDE_PARAMS},
        "baseline_wide_best": wide_best,
        "models": {},
    }
    for model in models:
        a_runs = []
        for seed in seeds:
            pred, d, _ = run_predictions(exp, model, seed, "test", paths, device)
            a, c_run, o_run, b_run = cell_sums(pred, d)
            if not (np.array_equal(o_run, origins) and np.array_equal(b_run, blocks) and np.allclose(c_run, c)):
                raise SystemExit(f"{exp}_{model}_s{seed}: test windows differ from the baseline windows")
            run_file = paths.metrics / f"{exp}_{model}_s{seed}_test.json"
            locked_mae = json.loads(run_file.read_text())["mae_main"]
            if not _close(a.sum() / c.sum(), locked_mae):
                raise SystemExit(f"{run_file.name}: MAE {a.sum() / c.sum():.6f} != locked {locked_mae:.6f}")
            a_runs.append(a)
        a_m = np.stack(a_runs)
        vs = {f"locked_{best} (claimed)": skill_summary(a_m, a0, c, weights)}
        for f in B.PARAMS:
            if f != best:
                vs[f"locked_{f}"] = skill_summary(a_m, base_cells[f][0], c, weights)
        vs[f"wide_{wide_best} (val choice)"] = skill_summary(a_m, wide_cells[wide_best][0], c, weights)
        out["models"][model] = {"mae": float((a_m.sum((1, 2)) / c.sum()).mean()), "skill_vs": vs}
    return out


def to_markdown(rep: dict) -> str:
    lines = ["# Post-hoc robustness of the test claims", "", rep["note"], ""]
    for area, r in rep["areas"].items():
        lines += [f"## Area {area} ({r['exp']}): {r['n_origins']} origins, {r['n_test_blocks']} test blocks", "",
                  "Baselines, test MAE h1-3 (mm), setting chosen on validation:", "",
                  "| family | locked grid | wide grid |", "|---|---|---|"]
        for f in WIDE_PARAMS:
            lk = r["baselines_locked"].get(f)
            wd = r["baselines_wide"][f]
            lk_s = f"{lk['test_mae']:.3f} ({lk['param']})" if lk else "-"
            lines.append(f"| {f} | {lk_s} | {wd['test_mae']:.3f} ({wd['param']}) |")
        lines += ["", f"Locked best: {r['baseline_locked_best']}; wide-grid best on validation: {r['baseline_wide_best']}.", ""]
        for model, m in r["models"].items():
            lines += [f"**{model}** (test MAE {m['mae']:.3f} mm)", "",
                      "| against | skill | CI blocks only | CI dates only | CI dates + blocks |", "|---|---|---|---|---|"]
            for name, s in m["skill_vs"].items():
                ci = [f"{100 * s[f'ci95_{k}'][0]:+.1f} to {100 * s[f'ci95_{k}'][1]:+.1f} %"
                      for k in ("blocks_only", "dates_only", "dates_and_blocks")]
                lines.append(f"| {name} | {100 * s['skill']:+.1f} % | " + " | ".join(ci) + " |")
            lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true", help="required: reads the locked test split")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--models", nargs="+", default=["lstm", "cnn"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    _guard("test", a.final)
    paths = get_paths(a.synthetic)
    rng = np.random.default_rng(0)
    rep = {
        "note": ("Post-hoc, computed after the single test scoring. Same locked checkpoints, baselines and "
                 "test windows; nothing retrained or retuned. claims.json stays the record. "
                 f"Bootstrap {N_BOOT}x: blocks with replacement, origins by moving blocks of {DATE_BLOCK}. "
                 "Wide-grid baselines are chosen on validation, as the locked ones were."),
        "seeds": a.seeds,
        "areas": {area: area_report(area, paths, a.models, a.seeds, a.device, rng) for area in AREA_EXP},
    }
    (paths.metrics / "robustness.json").write_text(json.dumps(rep, indent=1))
    (paths.metrics / "robustness.md").write_text(to_markdown(rep))
    print(to_markdown(rep))


if __name__ == "__main__":
    main()
