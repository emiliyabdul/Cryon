"""Foundation-model results: table, paired block-bootstrap claims, ensemble, figures, summary
(plan sections 9, 10 and 16.5).

    python -m cryon.fm.evaluate_fm --split val                     # preview on validation
    python -m cryon.fm.evaluate_fm --split test --final            # after the one test scoring
    CRYON_RUN=v2 python -m cryon.fm.evaluate_fm --split test --final --compare .   # v2, plus v1 next to it

Reads results/metrics/fm/*.json (+ *_pred.npz), the original LSTM JSONs and checkpoints, and
baselines_<area>.json (all read only). Writes the ensemble (mean of the original LSTM and Chronos-2 fine-tuned,
same seed) to results/metrics/fm/, then fm_results_<split>.json, fm_claims_<split>.json (fm_claims.json for test),
summary_fm_<split>.md and results/figures/fm/*.png.
Pairing: every model is scored on the same windows, so per-block errors are resampled together
(the same bootstrap weights for both models of a difference).
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..config import CONFIGS, Paths, get_paths, run_tag
from ..evaluate import N_BOOT, _boot_weights, _ci, _mae_draws, _pooled, run_predictions
from . import common as C

OWN = {"A": "E1", "B": "E2"}
REFERENCE = ("baseline", "lstm")
ENSEMBLE = "ens_lstm_chronos2"
LABEL = {"baseline": "best baseline", "lstm": "LSTM (original)", "chronos2_zs": "Chronos-2 zero-shot",
         "chronos2_zs_c60": "Chronos-2 zero-shot, 60 steps", "chronos2_zs_c120": "Chronos-2 zero-shot, 120 steps",
         "chronos2_zs_neigh": "Chronos-2 zero-shot + neighbours",
         "chronos2_zs_neighfill": "Chronos-2 zero-shot + neighbours + flag",
         "chronos2_ft": "Chronos-2 fine-tuned", "chronos2_ft_neigh": "Chronos-2 fine-tuned + neighbours",
         "chronos2_ft_neighfill": "Chronos-2 fine-tuned + neighbours + flag", "chronos2_lora": "Chronos-2 LoRA",
         "chronos2_lora_lr0.0001": "Chronos-2 LoRA, lr 1e-4",
         "moment256_mlp": "MOMENT 256 steps + MLP", "moment256_ridge": "MOMENT 256 steps + ridge",
         "moment30_mlp": "MOMENT 30 steps + MLP", "moment30_ridge": "MOMENT 30 steps + ridge",
         "chronos2emb30_mlp": "Chronos-2 embeddings + MLP", "chronos2emb30_ridge": "Chronos-2 embeddings + ridge",
         "chronos2emb120_mlp": "Chronos-2 embeddings 120 steps + MLP",
         "chronos2emb120_ridge": "Chronos-2 embeddings 120 steps + ridge",
         ENSEMBLE: "Ensemble LSTM + Chronos-2 fine-tuned"}
COLOR = {"baseline": "#7f7f7f", "lstm": "#1f77b4", "chronos2_zs": "#ff7f0e", "chronos2_ft": "#d62728",
         "chronos2_ft_cov": "#9467bd", "moment": "#2ca02c", "chronos2emb": "#bcbd22", ENSEMBLE: "#17becf"}


def label(m: str) -> str:
    return LABEL.get(m, m)


def color(m: str) -> str:
    if m in COLOR:
        return COLOR[m]
    if m.startswith("chronos2_ft_"):
        return COLOR["chronos2_ft_cov"]
    for k in ("moment", "chronos2emb", "chronos2_zs"):
        if m.startswith(k):
            return COLOR[k]
    return "#333333"


# ---- loading -------------------------------------------------------------------------

def fm_runs(paths: Paths, split: str) -> dict[tuple[str, str], list[dict]]:
    """{(exp, model): runs sorted by seed} from results/metrics/fm/."""
    out = defaultdict(list)
    for f in sorted((paths.metrics / "fm").glob(f"E*_s*_{split}.json")):
        r = json.loads(f.read_text())
        out[(r["exp"], r["model"])].append(r)
    return {k: sorted(v, key=lambda r: r["seed"]) for k, v in out.items()}


def lstm_runs(paths: Paths, split: str) -> dict[str, list[dict]]:
    out = {}
    for exp in ("E1", "E2", "E3", "E4", "E5"):
        fs = [paths.metrics / f"{exp}_lstm_s{s}_{split}.json" for s in (0, 1, 2)]
        if all(f.exists() for f in fs):
            out[exp] = [json.loads(f.read_text()) for f in fs]
    return out


def baseline(paths: Paths, area: str, split: str) -> dict | None:
    f = paths.metrics / f"baselines_{area}.json"
    if not f.exists():
        return None
    b = json.loads(f.read_text())
    fam = b["families"][b["best"]]
    return {**fam[split], "name": b["best"]} if split in fam else None


def all_runs(paths: Paths, split: str) -> dict[tuple[str, str], list[dict]]:
    runs = dict(fm_runs(paths, split))
    for exp, rs in lstm_runs(paths, split).items():
        runs[(exp, "lstm")] = rs
    for exp, area in (("E1", "A"), ("E2", "B"), ("E3", "B"), ("E4", "B"), ("E5", "B")):
        b = baseline(paths, area, split)
        if b:
            runs[(exp, "baseline")] = [{**b, "model": "baseline", "exp": exp, "seed": 0}]
    return runs


def fm_models(runs: dict) -> list[str]:
    return sorted({m for _, m in runs if m not in REFERENCE})


# ---- ensemble (CPU: LSTM predictions are recomputed from the locked checkpoints) ------------

def make_ensemble(paths: Paths, split: str, device: str = "cpu") -> int:
    """Mean of the original LSTM and Chronos-2 fine-tuned predictions, per experiment and seed."""
    n = 0
    for exp in ("E1", "E2", "E3"):
        for seed in (0, 1, 2):
            f = C.fm_dir(paths) / f"{exp}_chronos2_ft_s{seed}_{split}_pred.npz"
            if not f.exists():
                continue
            z = np.load(f)
            lstm, d, _ = run_predictions(exp, "lstm", seed, split, paths, device)
            if not (np.array_equal(z["pixel_id"], d["pixel_id"]) and np.array_equal(z["t0"], d["t0"])):
                raise ValueError(f"{f.name}: windows differ from the LSTM's, cannot average")
            C.write_metrics(paths, exp, ENSEMBLE, seed, split, "A" if exp == "E1" else "B",
                            (lstm + z["pred"]) / 2, d, {"members": ["lstm", "chronos2_ft"]})
            n += 1
    return n


# ---- table and claims ----------------------------------------------------------------

def table(runs: dict) -> dict:
    out = {}
    for (exp, model), rs in sorted(runs.items()):
        mae, rmse = np.array([r["mae"] for r in rs]), np.array([r["rmse"] for r in rs])
        main = np.array([r["mae_main"] for r in rs])
        row = {"n_seeds": len(rs), "mae_mean": mae.mean(0).tolist(), "mae_std": mae.std(0).tolist(),
               "rmse_mean": rmse.mean(0).tolist(), "mae_main_mean": float(main.mean()),
               "mae_main_std": float(main.std())}
        if "coverage_80" in rs[0]:
            row["coverage_80_mean"] = np.mean([r["coverage_80"] for r in rs], 0).tolist()
        if "mae_by_motion" in rs[0]:
            row["mae_by_motion"] = [float(np.mean([r["mae_by_motion"][i]["mae_main"] or np.nan for r in rs]))
                                    for i in range(len(rs[0]["mae_by_motion"]))]
        for k in ("params_m", "trainable_params_m", "cost", "train_cost", "embed_cost", "embed_params_m",
                  "context", "covariates", "lr", "best_step", "epochs"):
            if k in rs[0]:
                row[k] = rs[0][k]
        out[f"{exp}_{model}"] = row
    return out


def _same_blocks(*groups: list[dict]) -> None:
    ref = groups[0][0]["blocks"]
    for g in groups:
        for r in g:
            if r["blocks"] != ref:
                raise ValueError(f"{r.get('run', r['model'])}: scored on different blocks, cannot pair")


def _mae(a: np.ndarray, c: np.ndarray) -> float:
    return float((a.sum(1) / c.sum()).mean())


def skill_claim(model_runs, base_runs, rng) -> dict:
    _same_blocks(model_runs, base_runs)
    a, c = _pooled(model_runs)
    b, _ = _pooled(base_runs)
    w = _boot_weights(len(c), rng)
    pt = 1 - _mae(a, c) / _mae(b, c)
    ci = _ci(1 - _mae_draws(a, c, w) / _mae_draws(b, c, w))
    return {"allowed": bool(pt > 0 and ci[0] > 0), "skill": pt, "ci95": ci, "n_blocks": len(c)}


def diff_claim(better_runs, worse_runs, rng) -> dict:
    """MAE(worse) - MAE(better), paired: positive with the interval above 0 = `better` is better."""
    _same_blocks(better_runs, worse_runs)
    a, c = _pooled(better_runs)
    b, _ = _pooled(worse_runs)
    w = _boot_weights(len(c), rng)
    pt = _mae(b, c) - _mae(a, c)
    ci = _ci(_mae_draws(b, c, w) - _mae_draws(a, c, w))
    return {"allowed": bool(pt > 0 and ci[0] > 0), "mae_reduction_mm": pt, "ci95": ci, "n_blocks": len(c)}


def ratio_claim(e3, e2, rng) -> dict:
    a3, c3 = _pooled(e3)
    a2, c2 = _pooled(e2)
    w = _boot_weights(len(c3), rng)
    r = _mae(a3, c3) / _mae(a2, c2)
    return {"allowed": bool(r <= 1.10), "e3_over_e2": r, "ci95": _ci(_mae_draws(a3, c3, w) / _mae_draws(a2, c2, w))}


def coverage_claim(rs: list[dict]) -> dict:
    cov = float(np.mean([np.mean(r["coverage_80"][:3]) for r in rs]))
    return {"allowed": bool(0.70 <= cov <= 0.90), "coverage_h1_3": cov, "target": [0.70, 0.90]}


def claims(runs: dict) -> dict:
    rng = np.random.default_rng(0)
    out = {}
    has = lambda e, m: (e, m) in runs
    models = fm_models(runs)
    for area, exp in OWN.items():
        for m in models:
            if not has(exp, m):
                continue
            if has(exp, "baseline"):
                out[f"{m}_beats_baseline_{area}"] = skill_claim(runs[(exp, m)], runs[(exp, "baseline")], rng)
            if has(exp, "lstm"):
                out[f"{m}_beats_lstm_{area}"] = diff_claim(runs[(exp, m)], runs[(exp, "lstm")], rng)
            if "coverage_80" in runs[(exp, m)][0]:
                out[f"{m}_coverage_ok_{area}"] = coverage_claim(runs[(exp, m)])
        if has(exp, "chronos2_ft") and has(exp, "chronos2_zs"):
            out[f"ft_beats_zs_{area}"] = diff_claim(runs[(exp, "chronos2_ft")], runs[(exp, "chronos2_zs")], rng)
        for m in models:
            if m.startswith("chronos2_zs_") and has(exp, m) and has(exp, "chronos2_zs"):
                out[f"{m}_beats_chronos2_zs_{area}"] = diff_claim(runs[(exp, m)], runs[(exp, "chronos2_zs")], rng)
            if m.startswith("chronos2_ft_") and has(exp, m) and has(exp, "chronos2_ft"):
                out[f"{m}_beats_chronos2_ft_{area}"] = diff_claim(runs[(exp, m)], runs[(exp, "chronos2_ft")], rng)
    for m in models:
        if has("E3", m) and has("E2", m):
            out[f"{m}_transfers"] = ratio_claim(runs[("E3", m)], runs[("E2", m)], rng)
    if has("E4", "chronos2_ft"):
        if has("E3", "chronos2_ft"):
            out["ft_finetune_on_B_helps"] = {**diff_claim(runs[("E4", "chronos2_ft")], runs[("E3", "chronos2_ft")], rng), "vs": "E3"}
        if has("E5", "chronos2_ft"):
            out["ft_starting_from_A_helps"] = {**diff_claim(runs[("E4", "chronos2_ft")], runs[("E5", "chronos2_ft")], rng), "vs": "E5"}
    out["note"] = (f"Horizons 1-3 pooled. Intervals: {N_BOOT} block-bootstrap draws, paired (same draws for both "
                   "models). 'allowed' = point estimate in the claimed direction and 95 % interval excluding 0 "
                   "(transfer: E3/E2 <= 1.10; coverage: 80 % band covers 70-90 % of targets, h1-3).")
    return out


# ---- figures and summary ---------------------------------------------------------------

def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def bar_models(runs: dict) -> list[str]:
    ms = fm_models(runs)
    cov_ft = [m for m in ms if m.startswith("chronos2_ft_")]
    want = ["baseline", "lstm", "chronos2_zs", "chronos2_ft", *cov_ft, "moment256_mlp", "chronos2emb30_mlp", ENSEMBLE]
    return [m for m in want if any((e, m) in runs for e in OWN.values())]


def fig_mae(versions: dict[str, dict], out: Path) -> None:
    plt = _plt()
    fig, axes = plt.subplots(1, len(versions), figsize=(7.5 * len(versions), 4.6), squeeze=False, sharey=True)
    for ax, (ver, runs) in zip(axes[0], versions.items()):
        ms = bar_models(runs)
        width = 0.8 / max(len(ms), 1)
        for gi, exp in enumerate(OWN.values()):
            for j, m in enumerate(ms):
                if (exp, m) in runs:
                    x = np.array([r["mae_main"] for r in runs[(exp, m)]])
                    ax.bar(gi + (j - len(ms) / 2 + 0.5) * width, x.mean(), width * 0.9, yerr=x.std(),
                           color=color(m), label=label(m) if gi == 0 else None, capsize=2)
        ax.set_xticks(range(len(OWN)), [f"Area {a} ({e})" for a, e in OWN.items()])
        ax.set_title(f"{ver}: MAE, horizons 1-3 (mean ± std over seeds)")
        ax.set_ylabel("MAE (mm)")
        ax.grid(axis="y", alpha=0.3)
    axes[0][0].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_skill(cl: dict, models: list[str], out: Path) -> None:
    plt = _plt()
    rows = [(m, a, cl[f"{m}_beats_baseline_{a}"]) for m in models for a in OWN if f"{m}_beats_baseline_{a}" in cl]
    fig, ax = plt.subplots(figsize=(7.5, 0.6 + 0.32 * len(rows)))
    for y, (m, a, c) in enumerate(rows):
        s, lo, hi = 100 * c["skill"], 100 * c["ci95"][0], 100 * c["ci95"][1]
        ax.errorbar(s, y, xerr=[[s - lo], [hi - s]], fmt="o", color=color(m), capsize=3)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(range(len(rows)), [f"{label(m)}, {a}" for m, a, _ in rows], fontsize=7)
    ax.set_xlabel("skill vs best baseline (%), 95 % interval")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_context(runs: dict, out: Path) -> None:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5, 3.6))
    for area, exp in OWN.items():
        pts = [(L, runs[(exp, m)][0]["mae_main"]) for L, m in ((30, "chronos2_zs"), (60, "chronos2_zs_c60"),
                                                             (120, "chronos2_zs_c120")) if (exp, m) in runs]
        if pts:
            ax.plot(*zip(*pts), "o-", label=f"Area {area}")
    ax.set_xlabel("context length (12-day steps)")
    ax.set_ylabel("MAE h1-3 (mm)")
    ax.set_title("Chronos-2 zero-shot: longer history")
    ax.set_xticks([30, 60, 120])
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_horizon(runs: dict, out: Path) -> None:
    plt = _plt()
    days = np.array([1, 2, 3, 8, 15]) * 12
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, (area, exp) in zip(axes, OWN.items()):
        for m in bar_models(runs):
            if (exp, m) in runs:
                ax.plot(days, np.mean([r["mae"] for r in runs[(exp, m)]], 0), "o-", color=color(m), label=label(m))
        ax.set_title(f"Area {area} ({exp})")
        ax.set_xlabel("horizon (days)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("MAE (mm)")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_coverage(runs: dict, out: Path) -> None:
    plt = _plt()
    days = np.array([1, 2, 3, 8, 15]) * 12
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, (area, exp) in zip(axes, OWN.items()):
        for m in fm_models(runs):
            rs = runs.get((exp, m))
            if rs and "coverage_80" in rs[0] and not m.startswith("chronos2_zs_c"):
                ax.plot(days, np.mean([r["coverage_80"] for r in rs], 0), "o-", color=color(m), label=label(m))
        ax.axhspan(0.70, 0.90, color="0.9", zorder=0)
        ax.axhline(0.80, color="k", lw=0.8, ls="--")
        ax.set_title(f"Area {area}: share of targets inside the 0.1-0.9 band")
        ax.set_xlabel("horizon (days)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("coverage (ideal 0.80)")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_motion(tab: dict, runs: dict, out: Path) -> None:
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, (area, exp) in zip(axes, OWN.items()):
        for m in bar_models(runs):
            row = tab.get(f"{exp}_{m}")
            if row and "mae_by_motion" in row:
                ax.plot(["slow", "medium", "fast"], row["mae_by_motion"], "o-", color=color(m), label=label(m))
        ax.set_title(f"Area {area}: MAE h1-3 by motion tertile")
        ax.set_xlabel("change over the 30-step context")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("MAE (mm)")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def _fmt_cost(row: dict) -> tuple[str, str, str]:
    def get(k, sub):
        v = row.get(k)
        return v.get(sub, {}) if isinstance(v, dict) else {}
    tc, pc, ec = get("train_cost", "fit"), get("cost", "predict"), get("embed_cost", "embed")
    train = f"{tc['seconds'] / 60:.1f} min" if "seconds" in tc else "-"
    infer = pc.get("seconds_per_1000", ec.get("seconds_per_1000"))
    mem = tc.get("peak_gpu_gb", pc.get("peak_gpu_gb", ec.get("peak_gpu_gb")))
    return train, "-" if infer is None else f"{infer:.3f} s", "-" if mem is None else f"{mem:.1f} GB"


def summary_md(tab: dict, cl: dict, split: str, ver: str) -> str:
    lines = [f"# Foundation models, {ver}, {split} split", "",
             "MAE in mm, horizons 1-3 pooled, mean ± std over seeds. Coverage = share of targets inside the "
             "0.1-0.9 quantile band (ideal 0.80).", "",
             "| Exp | Model | MAE h1-3 | Coverage h1 | Params (M) | Trainable (M) | Training | Inference / 1000 | Peak GPU |",
             "|---|---|---|---|---|---|---|---|---|"]
    for key, row in tab.items():
        exp, model = key.split("_", 1)
        cov = f"{row['coverage_80_mean'][0]:.2f}" if "coverage_80_mean" in row else "-"
        p = row.get("params_m", row.get("embed_params_m"))
        tp = row.get("trainable_params_m")
        train, infer, mem = _fmt_cost(row)
        lines.append(f"| {exp} | {label(model)} | {row['mae_main_mean']:.3f} ± {row['mae_main_std']:.3f} | "
                     f"{cov} | {'-' if p is None else f'{p:.1f}'} | {'-' if tp is None else f'{tp:.2f}'} | "
                     f"{train} | {infer} | {mem} |")
    lines += ["", "## Claims", "", "| Claim | Allowed | Estimate | 95 % interval |", "|---|---|---|---|"]
    for k, v in cl.items():
        if k == "note":
            continue
        if "coverage_h1_3" in v:
            lines.append(f"| {k} | {'yes' if v['allowed'] else 'no'} | {v['coverage_h1_3']:.3f} (coverage) | 0.70-0.90 |")
            continue
        est = v.get("skill", v.get("mae_reduction_mm", v.get("e3_over_e2")))
        unit = " (skill)" if "skill" in v else (" mm" if "mae_reduction_mm" in v else " (ratio)")
        lines.append(f"| {k} | {'yes' if v['allowed'] else 'no'} | {est:.4f}{unit} | "
                     f"[{v['ci95'][0]:.4f}, {v['ci95'][1]:.4f}] |")
    lines += ["", cl.get("note", "")]
    return "\n".join(lines) + "\n"


def run(paths: Paths, split: str, compare: Paths | None = None, ensemble: bool = True, device: str = "cpu") -> dict:
    ver = run_tag() or "v1"
    if ensemble:
        print(f"ensemble runs written: {make_ensemble(paths, split, device)}", flush=True)
    runs = all_runs(paths, split)
    if not fm_models(runs):
        raise SystemExit(f"no foundation-model results for {split} in {paths.metrics / 'fm'}")
    tab, cl = table(runs), claims(runs)
    d = C.fm_dir(paths)
    (d / f"fm_results_{split}.json").write_text(json.dumps(tab, indent=1))
    (d / ("fm_claims.json" if split == "test" else f"fm_claims_{split}.json")).write_text(json.dumps(cl, indent=1))
    (d / f"summary_fm_{split}.md").write_text(summary_md(tab, cl, split, ver))
    figs = paths.figures / "fm"
    figs.mkdir(parents=True, exist_ok=True)
    versions = {"v1": all_runs(compare, split), ver: runs} if compare is not None else {ver: runs}
    fig_mae(versions, figs / f"fig_fm_mae_{split}.png")
    fig_skill(cl, fm_models(runs), figs / f"fig_fm_skill_{split}.png")
    fig_context(runs, figs / f"fig_fm_context_{split}.png")
    fig_horizon(runs, figs / f"fig_fm_horizon_{split}.png")
    fig_coverage(runs, figs / f"fig_fm_coverage_{split}.png")
    fig_motion(tab, runs, figs / f"fig_fm_motion_{split}.png")
    print((d / f"summary_fm_{split}.md").read_text())
    return {"table": tab, "claims": cl}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--compare", help="root of the run to show next to this one (v1: '.')")
    ap.add_argument("--no-ensemble", action="store_true")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    C.guard(a.split, a.final)
    cmp = Paths(Path(a.compare).resolve(), CONFIGS / "splits") if a.compare else None
    run(get_paths(a.synthetic), a.split, cmp, not a.no_ensemble, a.device)


if __name__ == "__main__":
    main()
