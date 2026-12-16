"""Chronos-2: zero-shot, fine-tuned, with covariates, and as a feature extractor (plan sections 5-8, 16).
chronos-forecasting 3.0.0 (API checked on the server 2026-12-09).

    python -m cryon.fm.chronos2 zeroshot --split val --context 30 60 120 --cov none neigh neighfill
    python -m cryon.fm.chronos2 grid --lr 1e-5            # E1 seed 0 (A) and E2 seed 0 (B) at one lr
    python -m cryon.fm.chronos2 select                    # freeze lr_A, lr_B and the covariate variant
    python -m cryon.fm.chronos2 finetune-all --only E1 E2 # also E4 E5 COV LORA
    python -m cryon.fm.chronos2 finetune --exp E1 --seed 0 --lr 1e-5 --cov neighfill   # one run
    python -m cryon.fm.chronos2 score --split val
    python -m cryon.fm.chronos2 embed --context 30 120    # encoder embeddings for the heads (fm.heads)
    python -m cryon.fm.chronos2 zeroshot --split test --final ...   # once, at the end
    python -m cryon.fm.chronos2 score --split test --final          # once, at the end

Input of a window: its 30-step context in mm relative to the last value (`fm.data.context_mm`), and
optionally past covariates: the neighbour-annulus series (`neigh`) and the filled flag (`neighfill` = both).
Output: quantiles 0.1/0.5/0.9 of the next 15 steps; the median is the point forecast at horizons 1, 2, 3, 8, 15.
Fine-tuning series = 30 context + 15 future steps (target NaN where filled; covariates over the same 45 steps,
past-only), so each series has one forecast origin (min_past=30).
Learning rates: lr_A for E1 (and E4's starting model), lr_B for E2, E4 and E5, each chosen on its own area.
Checkpoints: checkpoints/fm/chronos2_<mode>[_<cov>]_<EXP>_lr<lr>_s<seed>/model (gitignored).
"""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from ..config import CONFIGS, Paths, data_cfg, deep_merge, get_paths, load_yaml, run_tag
from ..train import masked_mae_mm, pixel_fraction_mask, select
from ..windows import neighbour_series
from . import common as C
from .data import (PATH_STEPS, context_mm, covariates, future_covariates, future_paths, long_context_mm,
                   to_change)

MODEL_ID = "amazon/chronos-2"
QUANTILES = [0.1, 0.5, 0.9]
CONTEXT = 30
COVS = ("none", "neigh", "neighfill")
TRAIN_AREA = {"E1": "A", "E2": "B", "E4": "B", "E5": "B"}
TEST_AREA = {"E1": "A", "E2": "B", "E3": "B", "E4": "B", "E5": "B"}
OVERRIDE: dict = {}  # smoke runs: --max-steps / --eval-every / --limit


def cov_tag(cov: str) -> str:
    return "" if cov == "none" else f"_{cov}"


# ---- model access (replaced by fakes in the tests) ----------------------------------

def load_pipeline(src: str | Path, device: str):
    from chronos import Chronos2Pipeline
    return Chronos2Pipeline.from_pretrained(str(src), device_map=device)


def save_pipeline(pipe, path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    pipe.model.save_pretrained(str(path))


def n_params(model, trainable: bool = False) -> float:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable) / 1e6


def _inputs(ctx: np.ndarray, covs: dict | None, i: int, j: int):
    if not covs:
        return torch.from_numpy(np.ascontiguousarray(ctx[i:j, None, :], dtype=np.float32))
    return [{"target": ctx[k], "past_covariates": {n: v[k] for n, v in covs.items()}} for k in range(i, j)]


def forecast(pipe, ctx: np.ndarray, covs: dict | None = None, batch_size: int = 1024,
             chunk: int = 65536) -> np.ndarray:
    """(n, L) contexts in mm (+ optional past covariates, each (n, L)) -> (n, 15, 3) quantile paths in mm."""
    out = []
    for i in range(0, len(ctx), chunk):
        q, _ = pipe.predict_quantiles(_inputs(ctx, covs, i, min(i + chunk, len(ctx))),
                                      prediction_length=PATH_STEPS, quantile_levels=QUANTILES,
                                      batch_size=batch_size)
        out.append(torch.stack([t[0] for t in q]).float().cpu().numpy())
    return np.concatenate(out)


def score(paths: Paths, exp: str, model: str, seed: int, split: str, pipe, d: dict,
          ctx: np.ndarray | None = None, covs: dict | None = None, extra: dict | None = None) -> dict:
    ctx = context_mm(d) if ctx is None else ctx
    store: dict = {}
    with C.cost(store, "predict", len(ctx)):
        q = forecast(pipe, ctx, covs)
    lo, pred, hi = (to_change(q[:, :, i]) for i in range(3))  # quantiles 0.1, 0.5 (point forecast), 0.9
    return C.write_metrics(paths, exp, model, seed, split, TEST_AREA[exp], pred, d,
                           {"coverage_80": C.coverage(lo, hi, d), "cost": store, **(extra or {})})


# ---- zero-shot, context ablation, covariate variants ----------------------------------

def zeroshot(paths: Paths, split: str, contexts: list[int], covs: list[str], device: str,
             limit: int | None = None) -> None:
    pipe = load_pipeline(MODEL_ID, device)
    info = {"model_id": MODEL_ID, "params_m": n_params(pipe.model), "trainable_params_m": 0.0}
    for area in C.AREAS:
        d = C.load(paths, area, split, limit)
        cube = C.cube(paths, area) if any(c != CONTEXT for c in contexts) else None
        for L in contexts if "none" in covs else []:
            ctx = context_mm(d) if L == CONTEXT else long_context_mm(cube, d, L)
            name = "chronos2_zs" if L == CONTEXT else f"chronos2_zs_c{L}"
            score(paths, C.OWN_EXP[area], name, 0, split, pipe, d, ctx, extra={**info, "context": L})
        for cov in covs:
            if cov != "none":
                score(paths, C.OWN_EXP[area], f"chronos2_zs{cov_tag(cov)}", 0, split, pipe, d,
                      covs=covariates(d, cov), extra={**info, "context": CONTEXT, "covariates": cov})


# ---- fine-tuning ---------------------------------------------------------------------

def selected_path(paths: Paths) -> Path:
    return CONFIGS / "fm" / f"chronos2_ft_selected_{run_tag() or 'v1'}.yaml"


def ft_cfg(paths: Paths) -> dict:
    """Base config merged with the frozen choice of this run (if `select` has run) and smoke overrides."""
    cfg = load_yaml(CONFIGS / "fm" / "chronos2_ft.yaml")
    sel = selected_path(paths)
    return deep_merge(deep_merge(cfg, load_yaml(sel)) if sel.exists() else cfg, OVERRIDE)


def ckpt(paths: Paths, exp: str, seed: int, lr: float, cov: str = "none", lora: bool = False) -> Path:
    return C.ckpt_dir(paths) / f"chronos2_{'lora' if lora else 'ft'}{cov_tag(cov)}_{exp}_lr{lr:g}_s{seed}"


def _time_split(d: dict, frac: float) -> tuple[dict, dict]:
    """Fit on windows with t0 in the first `frac` of the period, choose on the rest (original E4/E5)."""
    lo, hi = int(d["t0"].min()), int(d["t0"].max())
    early = d["t0"] <= lo + frac * (hi - lo)
    return select(d, early), select(d, ~early)


def _make_callback(pipe, d_eval: dict, cov: str, every: int, patience: int, log: list):
    """Trainer callback: every `every` steps score the median forecast on d_eval (MAE h1-3, mm),
    keep the best weights in memory, stop after `patience` evaluations without improvement."""
    try:
        from transformers import TrainerCallback as Base
    except ImportError:  # tests without transformers
        Base = object
    ctx, covs = context_mm(d_eval), covariates(d_eval, cov)

    class BestOnVal(Base):
        best, bad, state_dict, trainable_m = np.inf, 0, None, None

        def on_train_begin(self, args, state, control, model=None, **kw):
            # counted on the model the trainer optimises: after fit() a LoRA model is merged back
            # into the base weights, so counting there reports every parameter as trainable
            if model is not None:
                self.trainable_m = n_params(model, trainable=True)
            return control

        def on_step_end(self, args, state, control, model=None, **kw):
            if state.global_step % every:
                return control
            view = copy.copy(pipe)
            view.model = model
            was_training = model.training
            model.eval()
            with torch.no_grad():
                pred = to_change(forecast(view, ctx, covs)[:, :, 1])
            if was_training:
                model.train()
            mae = masked_mae_mm(pred, d_eval["y"], d_eval["y_mask"])
            log.append({"step": int(state.global_step), "val_mae_main": float(mae)})
            print(f"step {state.global_step}: val MAE h1-3 {mae:.4f} mm", flush=True)
            if mae < self.best:
                self.best, self.bad = mae, 0
                self.state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                self.bad += 1
                if self.bad >= patience:
                    control.should_training_stop = True
            return control

    return BestOnVal()


@lru_cache(maxsize=2)
def _neighbours(paths: Paths, area: str) -> np.ndarray:
    w = data_cfg()["windows"]
    return neighbour_series(C.cube(paths, area), w["neigh_inner_km"], w["neigh_outer_km"])


def _series(paths: Paths, area: str, d: dict, cov: str) -> list:
    """Fine-tuning series: 45-step target (+ 45-step past covariates)."""
    cube = C.cube(paths, area)
    target = np.concatenate([context_mm(d), future_paths(cube, d)], axis=1)
    if cov == "none":
        return list(target)
    fut = future_covariates(cube, _neighbours(paths, area), d)
    full = {k: np.concatenate([v, fut[k]], axis=1) for k, v in covariates(d, cov).items()}
    return [{"target": target[i], "past_covariates": {k: v[i] for k, v in full.items()}} for i in range(len(target))]


def finetune(paths: Paths, exp: str, seed: int, lr: float, device: str, cov: str = "none", lora: bool = False,
             limit: int | None = None, cfg: dict | None = None, init: str | Path | None = None) -> Path:
    """Fine-tune Chronos-2 for one experiment and seed; returns the checkpoint directory (skips if done)."""
    cfg = cfg or ft_cfg(paths)
    out = ckpt(paths, exp, seed, lr, cov, lora)
    if (out / "model" / "config.json").exists():
        print(f"{out.name}: done, skipped", flush=True)
        return out
    init = init or cfg.get("model_id", MODEL_ID)
    if exp == "E4" and not Path(init).exists():
        raise SystemExit(f"E4 starts from the E1 model of seed {seed}: {init} is missing, fine-tune E1 first")
    if lora:
        try:
            import peft  # noqa: F401
        except ImportError:
            # chronos falls back to full fine-tuning without peft, with only a warning
            raise SystemExit("LoRA needs peft: .venv-chronos/bin/python -m pip install peft") from None
    area = TRAIN_AREA[exp]
    d = C.load(paths, area, "train", limit)
    if exp in ("E4", "E5"):
        d = select(d, pixel_fraction_mask(d, cfg["finetune_frac"], cfg["finetune_seed"]))
        d, d_eval = _time_split(d, cfg["fit_time_frac"])
        d_eval = C.subsample(d_eval, cfg["n_val_eval"], seed=0)
    else:
        d_eval = C.subsample(C.load(paths, area, "val", limit), cfg["n_val_eval"], seed=0)
    d = C.subsample(d, cfg["n_train"], seed)
    series = _series(paths, area, d, cov)
    pipe = load_pipeline(init, device)
    log: list = []
    cb = _make_callback(pipe, d_eval, cov, cfg["eval_every"], cfg["patience"], log)
    torch.manual_seed(seed)
    np.random.seed(seed)
    store: dict = {}
    print(f"{out.name}: {len(series)} series, eval on {len(d_eval['X'])} windows", flush=True)
    with C.cost(store, "fit", len(series)):
        ft = pipe.fit(series, prediction_length=PATH_STEPS, context_length=CONTEXT, min_past=CONTEXT,
                      learning_rate=lr, num_steps=cfg["max_steps"], batch_size=cfg["batch_size"],
                      output_dir=str(out / "trainer"), finetune_mode="lora" if lora else "full",
                      callbacks=[cb])
    trainable = cb.trainable_m if cb.trainable_m is not None else n_params(ft.model, trainable=True)
    if cb.state_dict is not None:
        ft.model.load_state_dict(cb.state_dict)  # for LoRA: the peft-wrapped model, same keys as in training
    if lora and hasattr(ft.model, "merge_and_unload"):
        # fit() returns the peft wrapper, which would save only the adapter: fold it into plain weights
        ft.model = ft.model.merge_and_unload()
    save_pipeline(ft, out / "model")
    shutil.rmtree(out / "trainer", ignore_errors=True)
    best = min(log, key=lambda r: r["val_mae_main"]) if log else None
    (out / "train_log.json").write_text(json.dumps({
        "exp": exp, "seed": seed, "lr": lr, "cov": cov, "lora": lora, "init": str(init), "n_train": len(series),
        "n_eval": len(d_eval["X"]), "best": best, "curve": log, "cost": store,
        "params_m": n_params(ft.model), "trainable_params_m": trainable}, indent=1))
    return out


def lora_model(lr: float, cfg: dict) -> str:
    """`chronos2_lora` at the frozen lr_A (same lr as full fine-tuning); other LoRA lrs carry their lr."""
    return "chronos2_lora" if lr == float(cfg["lr_A"]) else f"chronos2_lora_lr{lr:g}"


def grid_model(lr: float) -> str:
    return f"chronos2_ft_lr{lr:g}"


def grid(paths: Paths, lr: float, device: str, limit: int | None = None) -> None:
    """One grid point on both areas: E1 seed 0 scored on A val, E2 seed 0 scored on B val."""
    cfg = ft_cfg(paths)
    for exp, area in (("E1", "A"), ("E2", "B")):
        out = finetune(paths, exp, 0, lr, device, limit=limit, cfg=cfg)
        score(paths, exp, grid_model(lr), 0, "val", load_pipeline(out / "model", device),
              C.load(paths, area, "val", limit), extra={"lr": lr})


def _val_mae(paths: Paths, name: str) -> float:
    f = C.fm_dir(paths) / f"{name}_val.json"
    if not f.exists():
        raise SystemExit(f"{f.name} missing: run that validation step first")
    return json.loads(f.read_text())["mae_main"]


def select_cfg(paths: Paths) -> dict:
    """Freeze lr per area (grid, validation, seed 0) and the covariate variant for covariate fine-tuning
    (zero-shot validation MAE h1-3, both areas pooled)."""
    import yaml
    cfg = load_yaml(CONFIGS / "fm" / "chronos2_ft.yaml")
    grid_val = {exp: {float(lr): _val_mae(paths, f"{exp}_{grid_model(lr)}_s0") for lr in cfg["grid_lr"]}
                for exp in ("E1", "E2")}
    cov_val = {cov: _val_mae(paths, f"E1_chronos2_zs{cov_tag(cov)}_s0") + _val_mae(paths, f"E2_chronos2_zs{cov_tag(cov)}_s0")
               for cov in ("neigh", "neighfill")}
    sel = {"lr_A": min(grid_val["E1"], key=grid_val["E1"].get), "lr_B": min(grid_val["E2"], key=grid_val["E2"].get),
           "cov_ft": min(cov_val, key=cov_val.get),
           "chosen_on": "validation: lr per area from the grid (seed 0), covariates from zero-shot (A+B)",
           "grid_val_mae_main": {e: {f"{k:g}": v for k, v in g.items()} for e, g in grid_val.items()},
           "zs_cov_val_mae_main_sum": cov_val, "date": time.strftime("%Y-%m-%d")}
    path = selected_path(paths)
    path.write_text("# Frozen by `python -m cryon.fm.chronos2 select`. Commit before test scoring.\n"
                    + yaml.safe_dump(sel, sort_keys=False))
    print(f"frozen: lr_A {sel['lr_A']:g}, lr_B {sel['lr_B']:g}, covariates {sel['cov_ft']} -> {path}", flush=True)
    return sel


def _frozen(cfg: dict) -> tuple[float, float, str]:
    if cfg.get("lr_A") is None:
        raise SystemExit("nothing frozen yet: run the grid, then `python -m cryon.fm.chronos2 select`")
    return float(cfg["lr_A"]), float(cfg["lr_B"]), cfg["cov_ft"]


def plan_runs(paths: Paths, cfg: dict) -> list[dict]:
    """Every fine-tuning run of the frozen config, in dependency order (E1 before E4)."""
    lr_a, lr_b, cov = _frozen(cfg)
    runs = []
    for s in cfg["seeds"]:
        runs += [{"group": "E1", "exp": "E1", "seed": s, "lr": lr_a},
                 {"group": "E2", "exp": "E2", "seed": s, "lr": lr_b},
                 {"group": "E4", "exp": "E4", "seed": s, "lr": lr_b, "init": ckpt(paths, "E1", s, lr_a) / "model"},
                 {"group": "E5", "exp": "E5", "seed": s, "lr": lr_b},
                 {"group": "COV", "exp": "E1", "seed": s, "lr": lr_a, "cov": cov},
                 {"group": "COV", "exp": "E2", "seed": s, "lr": lr_b, "cov": cov}]
    if cfg.get("lora"):
        for lr in [lr_a] + [float(x) for x in cfg.get("lora_extra_lr", []) if float(x) != lr_a]:
            runs.append({"group": "LORA", "exp": "E1", "seed": 0, "lr": lr, "lora": True})
    return runs


def finetune_all(paths: Paths, device: str, limit: int | None = None, only: list[str] | None = None) -> None:
    """Fine-tune the runs of the groups in `only` (E1 E2 E4 E5 COV LORA). Finished runs are skipped,
    so a job stopped at the Slurm time limit is simply submitted again."""
    cfg = ft_cfg(paths)
    want = {g.upper() for g in only} if only else {"E1", "E2", "E4", "E5", "COV", "LORA"}
    for r in plan_runs(paths, cfg):
        if r["group"] in want:
            finetune(paths, r["exp"], r["seed"], r["lr"], device, cov=r.get("cov", "none"),
                     lora=r.get("lora", False), limit=limit, cfg=cfg, init=r.get("init"))


def score_all(paths: Paths, split: str, device: str, limit: int | None = None) -> None:
    """Score every fine-tuned checkpoint of the frozen config. E3 = an E1 model on B, unchanged."""
    cfg = ft_cfg(paths)
    windows = {a: C.load(paths, a, split, limit) for a in C.AREAS}
    for r in plan_runs(paths, cfg):
        cov, lora = r.get("cov", "none"), r.get("lora", False)
        out = ckpt(paths, r["exp"], r["seed"], r["lr"], cov, lora)
        if not (out / "model" / "config.json").exists():
            print(f"{out.name}: no checkpoint, skipped", flush=True)
            continue
        log = json.loads((out / "train_log.json").read_text())
        extra = {"lr": r["lr"], "covariates": cov, "params_m": log["params_m"],
                 "trainable_params_m": log["trainable_params_m"], "train_cost": log["cost"],
                 "best_step": (log["best"] or {}).get("step")}
        pipe = load_pipeline(out / "model", device)
        name = lora_model(r["lr"], cfg) if lora else f"chronos2_ft{cov_tag(cov)}"
        for e in (("E1", "E3") if r["exp"] == "E1" and not lora else (r["exp"],)):
            d = windows[TEST_AREA[e]]
            score(paths, e, name, r["seed"], split, pipe, d, covs=covariates(d, cov), extra=extra)


# ---- encoder embeddings for the heads --------------------------------------------------

def pool(e: torch.Tensor) -> np.ndarray:
    """One vector per series: mean and last token of the first variate, concatenated."""
    e = e.float()
    while e.ndim > 2:
        e = e[0]
    return torch.cat([e.mean(0), e[-1]]).cpu().numpy()


def embed(paths: Paths, contexts: list[int], device: str, limit: int | None = None) -> None:
    from .heads import cache_path, train_index
    pipe = None
    for L in contexts:
        for area in C.AREAS:
            cube = C.cube(paths, area) if L != CONTEXT else None
            for split in ("train", "val", "test"):
                out = cache_path(paths, f"chronos2emb{L}", area, split)
                if out.exists():
                    print(f"{out.name}: cached", flush=True)
                    continue
                d = C.load(paths, area, split, limit)
                idx = train_index(len(d["X"])) if split == "train" else np.arange(len(d["X"]))
                d = select(d, np.isin(np.arange(len(d["X"])), idx))
                ctx = context_mm(d) if L == CONTEXT else long_context_mm(cube, d, L)
                pipe = pipe or load_pipeline(MODEL_ID, device)
                store: dict = {}
                with C.cost(store, "embed", len(ctx)):
                    parts = []
                    for i in range(0, len(ctx), 65536):
                        x = torch.from_numpy(np.ascontiguousarray(ctx[i : i + 65536, None, :]))
                        e, _ = pipe.embed(x, batch_size=1024, context_length=L)
                        parts.append(np.stack([pool(t) for t in e]))
                    emb = np.concatenate(parts).astype(np.float16)
                out.parent.mkdir(parents=True, exist_ok=True)
                np.savez(out, emb=emb, idx=idx, cost=json.dumps(store), params_m=n_params(pipe.model))
                print(f"{out.name}: {emb.shape} {store['embed']}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["zeroshot", "grid", "select", "finetune", "finetune-all", "score", "embed"])
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--context", type=int, nargs="+", default=[30])
    ap.add_argument("--cov", nargs="+", default=["none"], choices=COVS)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--exp", default="E1", help="finetune: one run (smoke tests, reruns)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", nargs="+", help="finetune-all: groups to run (E1 E2 E4 E5 COV LORA)")
    ap.add_argument("--limit", type=int, help="smoke runs: at most this many windows per file")
    ap.add_argument("--max-steps", type=int, help="smoke runs: fine-tuning steps")
    ap.add_argument("--eval-every", type=int, help="smoke runs: evaluation interval")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    C.guard(a.split, a.final)
    C.SMOKE = bool(a.limit)
    OVERRIDE.update({k: v for k, v in (("max_steps", a.max_steps), ("eval_every", a.eval_every),
                                       ("n_val_eval", a.limit)) if v})
    paths = get_paths(a.synthetic)
    print(f"run: {run_tag() or 'v1'}  device: {a.device}", flush=True)
    if a.command == "zeroshot":
        zeroshot(paths, a.split, a.context, a.cov, a.device, a.limit)
    elif a.command == "grid":
        if a.lr is None:
            raise SystemExit("grid needs --lr")
        grid(paths, a.lr, a.device, a.limit)
    elif a.command == "select":
        select_cfg(paths)
    elif a.command == "finetune":
        if a.lr is None:
            raise SystemExit("finetune needs --lr")
        cov = a.cov[0] if a.cov else "none"
        finetune(paths, a.exp.upper(), a.seed, a.lr, a.device, cov=cov, limit=a.limit)
    elif a.command == "finetune-all":
        finetune_all(paths, a.device, a.limit, a.only)
    elif a.command == "score":
        score_all(paths, a.split, a.device, a.limit)
    else:
        embed(paths, a.context, a.device, a.limit)


if __name__ == "__main__":
    main()
