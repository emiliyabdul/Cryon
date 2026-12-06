"""Scoring, skill, block bootstrap and claim checks (plan 'How results are judged').

    python -m cryon.evaluate --split val
    python -m cryon.evaluate --split test --final        # once, with locked settings

Errors are in mm. Skill = 1 - model MAE / best-baseline MAE, with the baseline
picked on validation. Claims pool horizons 1-3 (the main horizons).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import baselines as B
from . import windows as W
from .config import MODELS, Paths, data_cfg, get_paths, run_cfg, run_name
from .train import load_checkpoint, predict_mm

H = B.HORIZONS
MAIN = slice(0, 3)
N_BOOT = 1000
EXPERIMENTS = ("E1", "E2", "E3", "E4", "E5")


def block_stats(pred: np.ndarray, d: dict) -> dict:
    """Per-block sums of absolute and squared error and counts, per horizon (masked)."""
    err = pred - d["y"]
    m = d["y_mask"]
    blocks = np.unique(d["block_id"])
    out = {"blocks": blocks.tolist(), "abs_sum": [], "sq_sum": [], "count": []}
    for b in blocks:
        s = d["block_id"] == b
        out["abs_sum"].append((np.abs(err[s]) * m[s]).sum(0).tolist())
        out["sq_sum"].append(((err[s] ** 2) * m[s]).sum(0).tolist())
        out["count"].append(m[s].sum(0).tolist())
    return out


def summarize(stats: dict) -> dict:
    a, q, c = (np.array(stats[k]) for k in ("abs_sum", "sq_sum", "count"))
    return {"mae": (a.sum(0) / c.sum(0)).tolist(), "rmse": np.sqrt(q.sum(0) / c.sum(0)).tolist(),
            "mae_main": float(a[:, MAIN].sum() / c[:, MAIN].sum())}


def mae_by_quality(pred: np.ndarray, d: dict, bins: int = 3) -> list[dict]:
    edges = np.quantile(d["quality"], np.linspace(0, 1, bins + 1))
    which = np.clip(np.searchsorted(edges, d["quality"], side="right") - 1, 0, bins - 1)
    err = np.abs(pred - d["y"])
    out = []
    for i in range(bins):
        s = (which == i)[:, None] & d["y_mask"]
        out.append({"quality_lo": float(edges[i]), "quality_hi": float(edges[i + 1]),
                    "mae_main": float(err[:, MAIN][s[:, MAIN]].mean())})
    return out


def _guard(split: str, final: bool) -> None:
    if split == "test" and not final:
        raise SystemExit("test split is scored once with locked settings: pass --final")


def run_predictions(exp: str, model: str, seed: int, split: str, paths: Paths, device="cpu",
                    overrides: dict | None = None) -> tuple[np.ndarray, dict, dict]:
    """(pred mm, windows, cfg) of one run on its test area. E3 scores the E1 checkpoint unchanged."""
    cfg = run_cfg(exp, model, seed, overrides)
    src_exp = cfg["exp"]["init_from"] if cfg["exp"].get("train") is False else exp
    net, ck = load_checkpoint(paths.checkpoints / run_name(src_exp, model, seed) / "best.pt", device)
    d = W.rescale(W.load_windows(paths.processed, cfg["exp"]["test_area"], split), ck["scale"])
    pred = predict_mm(net, W.model_input(d, ck["cfg"]["model"]), ck["scale"], device)
    return pred, d, {**cfg, "_scale": ck["scale"]}


def evaluate_run(exp: str, model: str, seed: int, split: str, paths: Paths, device="cpu", final=False,
                 overrides: dict | None = None) -> dict:
    _guard(split, final)
    pred, d, cfg = run_predictions(exp, model, seed, split, paths, device, overrides)
    ck = {"scale": cfg.pop("_scale")}
    stats = block_stats(pred, d)
    res = {"run": cfg["name"], "exp": exp, "model": model, "seed": seed, "split": split,
           "test_area": cfg["exp"]["test_area"], "n_windows": len(d["X"]), "scale": ck["scale"],
           **summarize(stats), "mae_by_quality": mae_by_quality(pred, d), **stats}
    paths.metrics.mkdir(parents=True, exist_ok=True)
    (paths.metrics / f"{cfg['name']}_{split}.json").write_text(json.dumps(res))
    return res


def evaluate_baselines(area: str, paths: Paths, final: bool = False) -> dict:
    """Fit on train, choose settings on val, score on val (and test when final)."""
    tr, va = (W.load_windows(paths.processed, area, s) for s in ("train", "val"))
    te = W.load_windows(paths.processed, area, "test") if final else None
    res = B.run_baselines(tr, va, te)
    out = {"area": area, "best": res["_best"], "families": {}}
    for fam in B.PARAMS:
        entry = {"param": res[fam]["param"], "val_mae_main": res[fam]["val_mae"]}
        for split, d in (("val", va), ("test", te)):
            if d is None:
                continue
            st = block_stats(res[fam]["preds"][split], d)
            entry[split] = {**summarize(st), **st}
        out["families"][fam] = entry
    (paths.metrics / f"baselines_{area}.json").write_text(json.dumps(out, indent=1))
    return out


# ---- aggregation, bootstrap, claims -------------------------------------------------

def _load_runs(paths: Paths, exp: str, model: str, seeds: list[int], split: str) -> list[dict]:
    return [json.loads((paths.metrics / f"{run_name(exp, model, s)}_{split}.json").read_text()) for s in seeds]


def _pooled(runs: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """(S, nb) pooled main-horizon abs error per seed and (nb,) counts."""
    a = np.array([np.array(r["abs_sum"])[:, MAIN].sum(1) for r in runs])
    c = np.array(runs[0]["count"])[:, MAIN].sum(1)
    return a, c


def _boot_weights(nb: int, rng: np.random.Generator) -> np.ndarray:
    return rng.multinomial(nb, np.full(nb, 1 / nb), size=N_BOOT).astype(float)  # (B, nb) block draw counts


def _mae_draws(a: np.ndarray, c: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Mean over seeds of pooled MAE, for each bootstrap draw."""
    return ((w @ a.T) / (w @ c)[:, None]).mean(1)


def _ci(x: np.ndarray) -> list[float]:
    return np.percentile(x, [2.5, 97.5]).tolist()


def claims(paths: Paths, model: str, seeds: list[int], split: str) -> dict:
    rng = np.random.default_rng(0)
    base = {a: json.loads((paths.metrics / f"baselines_{a}.json").read_text()) for a in ("A", "B")}

    def run_pool(exp):
        return _pooled(_load_runs(paths, exp, model, seeds, split))

    def base_pool(area):
        fam = base[area]["families"][base[area]["best"]][split]
        return np.array(fam["abs_sum"])[:, MAIN].sum(1)[None], np.array(fam["count"])[:, MAIN].sum(1)

    out, nb = {}, {}
    for exp, area in (("E1", "A"), ("E2", "B")):
        a, c = run_pool(exp)
        ba, _ = base_pool(area)
        w = _boot_weights(len(c), rng)
        skill = 1 - _mae_draws(a, c, w) / _mae_draws(ba, c, w)
        pt = 1 - (a.sum(1) / c.sum()).mean() / (ba.sum() / c.sum())
        ci = _ci(skill)
        out[f"model_helps_{area}"] = {"allowed": bool(pt > 0 and ci[0] > 0), "skill": float(pt), "ci95": ci,
                                      "baseline": base[area]["best"], "n_test_blocks": len(c)}
    a2, c2 = run_pool("E2")
    a3, c3 = run_pool("E3")
    ratio = (a3.sum(1) / c3.sum()).mean() / (a2.sum(1) / c2.sum()).mean()
    w = _boot_weights(len(c3), rng)
    out["model_transfers"] = {"allowed": bool(ratio <= 1.10), "e3_over_e2": float(ratio),
                              "ci95": _ci(_mae_draws(a3, c3, w) / _mae_draws(a2, c2, w))}
    a4, c4 = run_pool("E4")
    a5, c5 = run_pool("E5")
    for key, (xa, xc), label in (("finetune_helps", (a3, c3), "E3"), ("starting_from_A_helps", (a5, c5), "E5")):
        w = _boot_weights(len(c4), rng)
        diff = _mae_draws(xa, xc, w) - _mae_draws(a4, c4, w)  # positive = E4 better
        pt = (xa.sum(1) / xc.sum()).mean() - (a4.sum(1) / c4.sum()).mean()
        ci = _ci(diff)
        out[key] = {"allowed": bool(pt > 0 and ci[0] > 0), "mae_reduction_mm": float(pt), "ci95": ci, "vs": label}
    out["note"] = ("Claims pool horizons 1-3. Intervals resample test blocks "
                   f"({N_BOOT}x); with few test blocks they are rough. Not-allowed claims are 'not shown'.")
    return out


def results_table(paths: Paths, models: list[str], seeds: list[int], split: str) -> dict:
    """MAE/RMSE per experiment, model and horizon: mean and spread over seeds, plus baselines."""
    table = {"horizons": H.tolist(), "runs": {}, "baselines": {}}
    for exp in EXPERIMENTS:
        for m in models:
            rs = _load_runs(paths, exp, m, seeds, split)
            mae, rmse = np.array([r["mae"] for r in rs]), np.array([r["rmse"] for r in rs])
            table["runs"][f"{exp}_{m}"] = {"test_area": rs[0]["test_area"], "n_seeds": len(rs),
                                           "mae_mean": mae.mean(0).tolist(), "mae_std": mae.std(0).tolist(),
                                           "rmse_mean": rmse.mean(0).tolist(), "rmse_std": rmse.std(0).tolist()}
    for area in ("A", "B"):
        b = json.loads((paths.metrics / f"baselines_{area}.json").read_text())
        table["baselines"][area] = {"best": b["best"],
                                    **{f: {"param": v["param"], **{k: v[split][k] for k in ("mae", "rmse")}}
                                       for f, v in b["families"].items()}}
    return table


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    _guard(a.split, a.final)
    paths = get_paths(a.synthetic).ensure()
    for area in ("A", "B"):
        evaluate_baselines(area, paths, final=a.split == "test")
    for exp in EXPERIMENTS:
        for m in a.models:
            for s in a.seeds:
                evaluate_run(exp, m, s, a.split, paths, a.device, a.final)
    (paths.metrics / f"results_{a.split}.json").write_text(json.dumps(results_table(paths, a.models, a.seeds, a.split), indent=1))
    if a.split == "test":
        (paths.metrics / "claims.json").write_text(json.dumps({m: claims(paths, m, a.seeds, "test") for m in a.models}, indent=1))


if __name__ == "__main__":
    main()
