"""Results report for one run: extended test metrics, figures and a summary table.

    python -m cryon.report                                  # v1 (repo root)
    CRYON_RUN=v2 python -m cryon.report --compare .         # v2, plus a v1 vs v2 comparison

Run it only after `cryon.evaluate --split test --final`: it re-scores the same locked
checkpoints and baselines on the test split with more metrics. Nothing is trained or
chosen here, so the test results stay valid. Output: results/report/ of the run.

Metrics (mm, masked targets only, per horizon; "main" pools horizons 1-3):
  MAE, RMSE, median absolute error, R^2 (1 - SSE/SST of the targets),
  within 5 / 10 mm (share of forecasts with |error| <= 5 or 10 mm, a tolerance accuracy),
  direction accuracy (share of changes >= 5 mm whose sign the forecast gets right).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import baselines as B
from . import windows as W
from .config import Paths, get_paths, load_yaml, CONFIGS, run_tag
from .evaluate import EXPERIMENTS, MAIN, run_predictions

H = B.HORIZONS
DAYS = H * B.STEP_DAYS
TOL = np.arange(0, 21)  # mm, tolerance curve
AREA_EXP = {"A": "E1", "B": "E2"}
EXP_LABEL = {"E1": "E1 A on A", "E2": "E2 B on B", "E3": "E3 A model on B", "E4": "E4 A fine-tuned on 10 % B",
             "E5": "E5 10 % B from scratch"}
MODEL_LABEL = {"lstm": "LSTM", "cnn": "CNN", "lstm_res": "LSTM residual", "cnn_res": "CNN residual",
               "lstm_sp": "LSTM spatial", "cnn_sp": "CNN spatial"}
COLORS = {"lstm": "#1f77b4", "cnn": "#ff7f0e", "lstm_res": "#2ca02c", "cnn_res": "#d62728",
          "lstm_sp": "#9467bd", "cnn_sp": "#8c564b"}
BASE_LABEL = {"persistence": "persistence", "linear": "linear trend", "mean": "mean of last k",
              "ridge": "ridge", "trend_seasonal": "trend + seasonal"}


def metrics(pred: np.ndarray, y: np.ndarray, m: np.ndarray) -> dict:
    out = {k: [] for k in ("mae", "rmse", "median_ae", "r2", "within_5mm", "within_10mm", "direction_acc")}
    for j in range(y.shape[1]):
        s = m[:, j]
        yt, e = y[s, j].astype(np.float64), (pred[s, j] - y[s, j]).astype(np.float64)
        ae = np.abs(e)
        out["mae"].append(float(ae.mean()))
        out["rmse"].append(float(np.sqrt((e ** 2).mean())))
        out["median_ae"].append(float(np.median(ae)))
        out["r2"].append(float(1 - (e ** 2).sum() / ((yt - yt.mean()) ** 2).sum()))
        out["within_5mm"].append(float((ae <= 5).mean()))
        out["within_10mm"].append(float((ae <= 10).mean()))
        big = np.abs(yt) >= 5
        out["direction_acc"].append(float((np.sign(pred[s, j][big]) == np.sign(yt[big])).mean()) if big.any() else None)
    s = m[:, MAIN]
    ae = np.abs(pred[:, MAIN] - y[:, MAIN])[s]
    out["mae_main"] = float(ae.mean())
    out["within_5mm_main"] = float((ae <= 5).mean())
    out["tolerance_main"] = [float((ae <= k).mean()) for k in TOL]
    return out


def _mean_over_seeds(ms: list[dict]) -> dict:
    out = {}
    for k in ms[0]:
        vals = [r[k] for r in ms]
        if isinstance(vals[0], list):
            arr = np.array([[np.nan if v is None else v for v in r] for r in vals], float)
            out[k] = np.nanmean(arr, 0).tolist()
            out[k + "_std"] = np.nanstd(arr, 0).tolist()
        else:
            out[k] = float(np.mean(vals))
            out[k + "_std"] = float(np.std(vals))
    return out


def compute(paths: Paths, models: list[str], seeds: list[int], device: str) -> tuple[dict, dict]:
    """Extended test metrics for baselines (per area) and every experiment x model (mean over seeds)."""
    ext, samples = {"baselines": {}, "runs": {}}, {}
    rng = np.random.default_rng(0)
    for area in ("A", "B"):
        tr, va, te = (W.load_windows(paths.processed, area, s) for s in ("train", "val", "test"))
        res = B.run_baselines(tr, va, te)
        ext["baselines"][area] = {"best": res["_best"],
                                  **{f: {"param": res[f]["param"], **metrics(res[f]["preds"]["test"], te["y"], te["y_mask"])}
                                     for f in B.PARAMS}}
        idx = rng.choice(len(te["y"]), min(20000, len(te["y"])), replace=False)
        samples[f"{area}_baseline"] = (res[res["_best"]]["preds"]["test"][idx], te["y"][idx], te["y_mask"][idx])
        print(f"{area}: baselines done (best {res['_best']})", flush=True)
    for exp in EXPERIMENTS:
        for m in models:
            per_seed = []
            for s in seeds:
                pred, d, cfg = run_predictions(exp, m, s, "test", paths, device)
                per_seed.append(metrics(pred, d["y"], d["y_mask"]))
                if s == seeds[0] and exp in AREA_EXP.values():
                    area = cfg["exp"]["test_area"]
                    idx = np.random.default_rng(0).choice(len(d["y"]), min(20000, len(d["y"])), replace=False)
                    samples[f"{area}_{m}"] = (pred[idx], d["y"][idx], d["y_mask"][idx])
            ext["runs"][f"{exp}_{m}"] = {"exp": exp, "model": m, "test_area": cfg["exp"]["test_area"],
                                         "n_seeds": len(seeds), **_mean_over_seeds(per_seed)}
            print(f"{exp} {m}: MAE h1-3 {ext['runs'][f'{exp}_{m}']['mae_main']:.2f} mm", flush=True)
    return ext, samples


# ---- figures ----------------------------------------------------------------------

def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.25, "font.size": 9})
    return plt


def fig_mae_horizon(ext: dict, models: list[str], out: Path, tag: str) -> None:
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=False)
    for ax, (area, exp) in zip(axes, AREA_EXP.items()):
        base = ext["baselines"][area]
        for f in B.PARAMS:
            best = f == base["best"]
            ax.plot(DAYS, base[f]["mae"], color="black" if best else "0.7", lw=2 if best else 1,
                    ls="--" if best else "-", label=f"baseline: {BASE_LABEL[f]}" + (" (best)" if best else ""))
        for m in models:
            r = ext["runs"][f"{exp}_{m}"]
            ax.errorbar(DAYS, r["mae"], yerr=r["mae_std"], color=COLORS.get(m), marker="o", ms=3, lw=1.5,
                        capsize=2, label=MODEL_LABEL.get(m, m))
        ax.set(title=f"Area {area} ({exp}), test split", xlabel="forecast horizon (days)", ylabel="MAE (mm)")
        ax.set_xticks(DAYS)
    axes[1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.suptitle(f"Forecast error by horizon [{tag}]")
    fig.tight_layout()
    fig.savefig(out / "fig_mae_by_horizon.png")
    plt.close(fig)


def fig_skill(claims: dict, models: list[str], out: Path, tag: str) -> None:
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(10, 0.5 * len(models) + 1.6), sharex=True)
    for ax, area in zip(axes, ("A", "B")):
        ys = np.arange(len(models))[::-1]
        for yv, m in zip(ys, models):
            c = claims[m][f"model_helps_{area}"]
            pt, lo, hi = 100 * c["skill"], 100 * c["ci95"][0], 100 * c["ci95"][1]
            ax.errorbar(pt, yv, xerr=[[pt - lo], [hi - pt]], fmt="o", color=COLORS.get(m), capsize=3)
            ax.text(hi + 0.3, yv, f"{pt:+.1f} %", va="center", fontsize=8)
        ax.axvline(0, color="black", lw=1)
        ax.set_yticks(ys, [MODEL_LABEL.get(m, m) for m in models])
        ax.set(title=f"Area {area}: skill vs best baseline ({claims[models[0]][f'model_helps_{area}']['baseline']})",
               xlabel="skill = 1 - MAE model / MAE baseline (%), 95 % CI")
    fig.suptitle(f"Does the model beat the best baseline? (horizons 1-3, test) [{tag}]")
    fig.tight_layout()
    fig.savefig(out / "fig_skill.png")
    plt.close(fig)


def fig_experiments(ext: dict, models: list[str], out: Path, tag: str) -> None:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(10, 4))
    w = 0.8 / len(models)
    for i, m in enumerate(models):
        vals = [ext["runs"][f"{e}_{m}"]["mae_main"] for e in EXPERIMENTS]
        err = [ext["runs"][f"{e}_{m}"]["mae_main_std"] for e in EXPERIMENTS]
        ax.bar(np.arange(5) + (i - (len(models) - 1) / 2) * w, vals, w, yerr=err, capsize=2,
               color=COLORS.get(m), label=MODEL_LABEL.get(m, m))
    for area, xs in (("A", (-0.45, 0.45)), ("B", (0.55, 4.45))):
        b = ext["baselines"][area]
        ax.hlines(b[b["best"]]["mae_main"], *xs, color="black", ls="--", lw=1.2)
        ax.text(xs[1], b[b["best"]]["mae_main"], f" best baseline {area}", va="bottom", ha="right", fontsize=7)
    ax.set_xticks(range(5), [EXP_LABEL[e] for e in EXPERIMENTS], fontsize=8)
    lo = min(ext["runs"][k]["mae_main"] for k in ext["runs"])
    ax.set_ylim(lo * 0.9, None)
    ax.set(ylabel="MAE horizons 1-3 (mm)", title=f"All experiments, test split (mean of seeds +- std) [{tag}]")
    ax.legend(fontsize=7, ncol=3)
    fig.tight_layout()
    fig.savefig(out / "fig_experiments.png")
    plt.close(fig)


def fig_scatter(samples: dict, model: str, out: Path, tag: str) -> None:
    plt = _plt()
    fig, axes = plt.subplots(2, 3, figsize=(11, 7))
    for row, area in enumerate(("A", "B")):
        for col, j in enumerate((0, 2, 4)):
            ax = axes[row, col]
            pred, y, m = samples[f"{area}_{model}"]
            s = m[:, j]
            yt, pt = y[s, j], pred[s, j]
            lim = np.percentile(np.abs(yt), 99)
            ax.hexbin(yt, pt, gridsize=50, extent=(-lim, lim, -lim, lim), bins="log", cmap="Blues", mincnt=1)
            ax.plot([-lim, lim], [-lim, lim], color="black", lw=0.8)
            r2 = 1 - ((pt - yt) ** 2).sum() / ((yt - yt.mean()) ** 2).sum()
            ax.set(title=f"Area {area}, {DAYS[j]} days: R2 {r2:.2f}, MAE {np.abs(pt - yt).mean():.1f} mm",
                   xlabel="observed change (mm)", ylabel="forecast change (mm)")
    fig.suptitle(f"{MODEL_LABEL.get(model, model)} forecast vs observed, test split, seed 0 [{tag}]")
    fig.tight_layout()
    fig.savefig(out / "fig_pred_vs_obs.png")
    plt.close(fig)


def fig_tolerance(ext: dict, models: list[str], out: Path, tag: str) -> None:
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, (area, exp) in zip(axes, AREA_EXP.items()):
        b = ext["baselines"][area]
        ax.plot(TOL, 100 * np.array(b[b["best"]]["tolerance_main"]), "k--", lw=2,
                label=f"best baseline ({BASE_LABEL[b['best']]})")
        for m in models:
            ax.plot(TOL, 100 * np.array(ext["runs"][f"{exp}_{m}"]["tolerance_main"]), color=COLORS.get(m),
                    label=MODEL_LABEL.get(m, m))
        ax.set(title=f"Area {area} ({exp})", xlabel="tolerance (mm)", ylabel="forecasts within tolerance (%)")
    axes[0].legend(fontsize=7)
    fig.suptitle(f"Tolerance accuracy, horizons 1-3, test split [{tag}]")
    fig.tight_layout()
    fig.savefig(out / "fig_tolerance.png")
    plt.close(fig)


def fig_noise(paths: Paths, out: Path, tag: str) -> bool:
    man = paths.raw / "licsar_manifest.json"
    if not man.exists():
        return False
    areas = json.loads(man.read_text())["areas"]
    if not all("noise_steps_mm" in a for a in areas.values()):
        return False
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7, 3.5))
    steps = list(next(iter(areas.values()))["noise_steps_mm"])
    w = 0.8 / len(areas)
    for i, (name, a) in enumerate(areas.items()):
        vals = [a["noise_steps_mm"][s] for s in steps]
        bars = ax.bar(np.arange(len(steps)) + (i - (len(areas) - 1) / 2) * w, vals, w, label=f"area {name}")
        ax.bar_label(bars, fmt="%.1f", fontsize=7)
    ax.set_xticks(range(len(steps)), [s.replace("_", " ") for s in steps])
    ax.set(ylabel="median spatial std per interferogram (mm)", title=f"Noise after each correction step [{tag}]")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "fig_noise_steps.png")
    plt.close(fig)
    return True


def fig_compare(this: dict, other: dict, models: list[str], out: Path, tags: tuple[str, str]) -> None:
    """v1 vs v2: MAE (h1-3) of best baseline and models, and skill with CI."""
    plt = _plt()
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for col, (area, exp) in enumerate(AREA_EXP.items()):
        ax = axes[0, col]
        names = ["best baseline"] + [MODEL_LABEL.get(m, m) for m in models]
        for k, (run, tag) in enumerate(((other, tags[0]), (this, tags[1]))):
            b = run["ext"]["baselines"][area]
            vals = [b[b["best"]]["mae_main"]] + [run["ext"]["runs"][f"{exp}_{m}"]["mae_main"] for m in models]
            bars = ax.bar(np.arange(len(names)) + (k - 0.5) * 0.4, vals, 0.4, label=tag, color=("0.6", "#1f77b4")[k])
            ax.bar_label(bars, fmt="%.2f", fontsize=6)
        ax.set_xticks(range(len(names)), names, rotation=20, fontsize=7)
        ax.set(title=f"Area {area} ({exp}): MAE horizons 1-3", ylabel="mm")
        ax.legend(fontsize=7)
        ax = axes[1, col]
        for k, (run, tag) in enumerate(((other, tags[0]), (this, tags[1]))):
            for i, m in enumerate(models):
                c = run["claims"][m][f"model_helps_{area}"]
                pt, lo, hi = 100 * c["skill"], 100 * c["ci95"][0], 100 * c["ci95"][1]
                ax.errorbar(i + (k - 0.5) * 0.3, pt, yerr=[[pt - lo], [hi - pt]], fmt="o", capsize=3,
                            color=("0.5", "#1f77b4")[k], label=tag if i == 0 else None)
        ax.axhline(0, color="black", lw=1)
        ax.set_xticks(range(len(models)), [MODEL_LABEL.get(m, m) for m in models], rotation=20, fontsize=7)
        ax.set(title=f"Area {area}: skill vs that run's best baseline (95 % CI)", ylabel="skill (%)")
        ax.legend(fontsize=7)
    fig.suptitle(f"{tags[0]} vs {tags[1]} (test split). Lower MAE in {tags[1]} partly reflects cleaner targets; "
                 "skill compares like with like.", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "fig_compare.png")
    plt.close(fig)


# ---- tables -----------------------------------------------------------------------

def _pct(x):
    return "n/a" if x is None else f"{100 * x:.1f} %"


def summary_md(ext: dict, claims: dict, audit: dict, models: list[str], tag: str, other: dict | None) -> str:
    L = [f"# Cryon results [{tag}]", "",
         "Test split, scored once with locked settings. Errors in mm of line-of-sight change from the last observed "
         "value. Horizons: " + ", ".join(f"{d} d" for d in DAYS) + ". 'h1-3' pools the first three horizons.", ""]
    L += ["## Noise", "", "| area | noise sigma (audit, mm) |", "|---|---|"]
    L += [f"| {a} | {v['noise_sigma_mm']:.2f} |" for a, v in audit["areas"].items()]
    L.append("")
    for area, exp in AREA_EXP.items():
        b = ext["baselines"][area]
        L += [f"## Area {area} ({EXP_LABEL[exp]})", "",
              "| forecaster | MAE " + " | MAE ".join(f"{d}d" for d in DAYS) + " | MAE h1-3 | RMSE 12d | R2 12d | R2 36d "
              "| within 5 mm (h1-3) | direction acc 12d | skill vs best baseline (95 % CI) |",
              "|---" * (len(DAYS) + 8) + "|"]

        def row(name, r, skill="-"):
            return (f"| {name} | " + " | ".join(f"{v:.2f}" for v in r["mae"]) + f" | {r['mae_main']:.2f} | "
                    f"{r['rmse'][0]:.2f} | {r['r2'][0]:.3f} | {r['r2'][2]:.3f} | {_pct(r['within_5mm_main'])} | "
                    f"{_pct(r['direction_acc'][0])} | {skill} |")

        for f in B.PARAMS:
            L.append(row(f"baseline {BASE_LABEL[f]} ({b[f]['param']})" + (" **best**" if f == b["best"] else ""), b[f]))
        for m in models:
            c = claims[m][f"model_helps_{area}"]
            sk = f"{100 * c['skill']:+.1f} % ({100 * c['ci95'][0]:+.1f} to {100 * c['ci95'][1]:+.1f})" + \
                 (" yes" if c["allowed"] else " no")
            L.append(row(f"**{MODEL_LABEL.get(m, m)}**", ext["runs"][f"{exp}_{m}"], sk))
        L.append("")
    L += ["## Transfer A to B", "", "| model | " + " | ".join(EXP_LABEL[e] for e in EXPERIMENTS) +
          " | E3/E2 (95 % CI) | fine-tune helps | start from A helps |", "|---" * 9 + "|"]
    for m in models:
        c = claims[m]
        t = c["model_transfers"]
        L.append(f"| {MODEL_LABEL.get(m, m)} | " + " | ".join(f"{ext['runs'][f'{e}_{m}']['mae_main']:.2f}" for e in EXPERIMENTS)
                 + f" | {t['e3_over_e2']:.3f} ({t['ci95'][0]:.3f}-{t['ci95'][1]:.3f}) "
                 f"| {c['finetune_helps']['mae_reduction_mm']:+.3f} mm | {c['starting_from_A_helps']['mae_reduction_mm']:+.3f} mm |")
    L += ["", "MAE h1-3 in mm, mean of seeds. Transfer is accepted if E3/E2 <= 1.10. "
          "'helps' columns: MAE reduction of E4 vs E3 and vs E5 (positive = E4 better).", ""]
    if other:
        L += [f"## Compared with {other['tag']}", "", f"| | {other['tag']} | {tag} |", "|---|---|---|"]
        for a in ("A", "B"):
            L.append(f"| noise sigma {a} (mm) | {other['audit']['areas'][a]['noise_sigma_mm']:.2f} | "
                     f"{audit['areas'][a]['noise_sigma_mm']:.2f} |")
        for area, exp in AREA_EXP.items():
            for run_key, name in [("_base", "best baseline")] + [(m, MODEL_LABEL.get(m, m)) for m in models]:
                def mae(run):
                    if run_key == "_base":
                        b = run["ext"]["baselines"][area]
                        return b[b["best"]]["mae_main"]
                    return run["ext"]["runs"][f"{exp}_{run_key}"]["mae_main"]
                L.append(f"| {area} {name}, MAE h1-3 (mm) | {mae(other):.2f} | {mae({'ext': ext}):.2f} |")
            for m in models:
                L.append(f"| {area} {MODEL_LABEL.get(m, m)}, skill | {100 * other['claims'][m][f'model_helps_{area}']['skill']:+.1f} % | "
                         f"{100 * claims[m][f'model_helps_{area}']['skill']:+.1f} % |")
        L += ["", "MAE is lower when the targets are less noisy, so compare skill (each run against its own "
              "best baseline) to judge the models.", ""]
    L += ["## Metric definitions", "", "- MAE / RMSE / R2: on the change from the last observed value, masked "
          "(filled or missing targets never scored).",
          "- within 5 mm: share of forecasts with absolute error <= 5 mm (tolerance accuracy).",
          "- direction acc: among true changes of at least 5 mm, share where the forecast has the same sign.",
          "- skill and its 95 % CI: from claims.json (block bootstrap, 1000 draws, horizons 1-3).", ""]
    return "\n".join(L)


def load_run(root: Path) -> dict:
    """Saved results of another run (root = repo root for v1, runs/<tag> otherwise)."""
    m = root / "results" / "metrics"
    rep = root / "results" / "report" / "extended.json"
    if not rep.exists():
        raise SystemExit(f"{rep} missing: run `python -m cryon.report` for that run first")
    return {"ext": json.loads(rep.read_text()), "claims": json.loads((m / "claims.json").read_text()),
            "audit": json.loads((m / "audit.json").read_text()),
            "tag": json.loads(rep.read_text()).get("tag", root.name)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--compare", type=Path, default=None, help="root of the run to compare with (v1: .)")
    ap.add_argument("--scatter-model", default="lstm")
    ap.add_argument("--synthetic", action="store_true", help="the synthetic smoke run (work/synthetic)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    paths = get_paths(a.synthetic)
    tag = "synthetic" if a.synthetic else (run_tag() or "v1")
    if not (paths.metrics / "claims.json").exists():
        raise SystemExit("claims.json missing: score the test split first (cryon.evaluate --split test --final)")
    claims = json.loads((paths.metrics / "claims.json").read_text())
    audit = json.loads((paths.metrics / "audit.json").read_text())
    models = list(claims)
    seeds = a.seeds or load_yaml(CONFIGS / "train.yaml")["seeds"]
    out = paths.root / "results" / "report"
    out.mkdir(parents=True, exist_ok=True)

    ext, samples = compute(paths, models, seeds, a.device)
    ext["tag"] = tag
    (out / "extended.json").write_text(json.dumps(ext, indent=1))
    fig_mae_horizon(ext, models, out, tag)
    fig_skill(claims, models, out, tag)
    fig_experiments(ext, models, out, tag)
    fig_tolerance(ext, models, out, tag)
    if f"A_{a.scatter_model}" in samples:
        fig_scatter(samples, a.scatter_model, out, tag)
    fig_noise(paths, out, tag)
    other = None
    if a.compare:
        other = load_run(a.compare.resolve())
        fig_compare({"ext": ext, "claims": claims}, other, models, out, (other["tag"], tag))
    (out / "summary.md").write_text(summary_md(ext, claims, audit, models, tag, other))
    print(f"wrote {out}: " + ", ".join(sorted(p.name for p in out.iterdir())), flush=True)


if __name__ == "__main__":
    main()
