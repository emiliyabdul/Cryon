"""Train one (experiment, model, seed) run, with checkpoint/resume (plan step 7).

    python -m cryon.train --exp e1 --model cnn --seed 0
    python -m cryon.train --exp e1 --model cnn --seed 0 --overfit     # debug job

A killed job resumes from checkpoints/<run>/last.pt when resubmitted.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import windows as W
from .config import EXTRA_MODELS, MODELS, Paths, get_paths, load_yaml, CONFIGS, run_cfg, run_name
from .models import build_model
from .split import Split


def _atomic_save(obj, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def pixel_fraction_mask(d: dict, frac: float, seed: int) -> np.ndarray:
    """Window mask keeping a random `frac` of pixels in every block."""
    keep_px: list[int] = []
    for b in np.unique(d["block_id"]):
        px = np.unique(d["pixel_id"][d["block_id"] == b])
        n = max(1, int(np.ceil(frac * len(px))))
        keep_px.extend(np.random.default_rng([seed, int(b)]).choice(px, n, replace=False).tolist())
    return np.isin(d["pixel_id"], keep_px)


def select(d: dict, mask: np.ndarray) -> dict:
    return {k: (v[mask] if isinstance(v, np.ndarray) and v.ndim and len(v) == len(mask) else v) for k, v in d.items()}


def load_checkpoint(path: Path, device="cpu") -> tuple[torch.nn.Module, dict]:
    ck = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ck["cfg"]["model"]).to(device)
    model.load_state_dict(ck["model"])
    return model, ck


@torch.no_grad()
def predict_mm(model, X: np.ndarray, scale: float, device="cpu", bs: int = 4096) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        xb = torch.from_numpy(X[i : i + bs]).to(device)
        out.append(model(xb).float().cpu().numpy())
    return np.concatenate(out) * scale


def masked_mae_mm(pred_mm: np.ndarray, y_mm: np.ndarray, mask: np.ndarray, cols=slice(0, 3)) -> float:
    return float(np.abs(pred_mm - y_mm)[:, cols][mask[:, cols]].mean())


def model_id(cfg: dict) -> str:
    """Model name used in run names: cnn, lstm, or the extra cnn_res / lstm_res."""
    return cfg["model"].get("name", cfg["model"]["type"])


def resolve_residual(cfg: dict, paths: Paths) -> dict:
    """residual_k: auto -> the window length chosen for the mean baseline on the training area (val split)."""
    if cfg["model"].get("residual_k") != "auto":
        return cfg
    area = cfg["exp"]["train_area"]
    f = paths.metrics / f"baselines_{area}.json"
    if not f.exists():
        raise SystemExit(f"{f} missing: run the baselines (cryon.evaluate) before residual models")
    cfg["model"]["residual_k"] = int(json.loads(f.read_text())["families"]["mean"]["param"])
    print(f"residual base: mean of last {cfg['model']['residual_k']} values ({area} baseline)", flush=True)
    return cfg


def prepare_data(cfg: dict, paths: Paths) -> dict:
    """Train/stop windows for the experiment, scaled with the right scale value."""
    exp, area = cfg["exp"], cfg["exp"]["train_area"]
    train = W.load_windows(paths.processed, area, "train")
    val = W.load_windows(paths.processed, area, "val")
    scale = float(train["scale"])
    ft = exp.get("finetune")
    if exp.get("init_from"):  # E4 keeps area A's scaling value
        src = paths.checkpoints / run_name(exp["init_from"], model_id(cfg), cfg["seed"]) / "best.pt"
        scale = float(torch.load(src, map_location="cpu", weights_only=False)["scale"])
    if ft:  # E4/E5: 10 % pixel sample, fit on first 85 % of the training period, stop on the last 15 %
        keep = pixel_fraction_mask(train, ft["frac"], cfg["data"]["split"]["seed"])
        train = select(train, keep)
        t_end = Split.load(paths.splits / f"{area}.json").bounds[0][1]
        fit_end = int(round(ft["fit_time_frac"] * t_end))
        hmax = max(cfg["data"]["horizons"])
        fit = select(train, train["t0"] + hmax < fit_end)
        val = select(train, train["t0"] >= fit_end - 1)
        train = fit
    return {"train": W.rescale(train, scale), "val": W.rescale(val, scale), "scale": scale}


def _tensors(d: dict, scale: float, device, model_cfg: dict):
    return (
        torch.from_numpy(W.model_input(d, model_cfg)).to(device),
        torch.from_numpy(d["y"] / scale).to(device),
        torch.from_numpy(d["y_mask"]).to(device),
    )


def huber_masked(pred, y, mask, delta):
    loss = F.huber_loss(pred.float(), y, delta=delta, reduction="none")
    return (loss * mask).sum() / mask.sum().clamp(min=1)


def train(cfg: dict, paths: Paths, device: str = "cpu", stop_after_epoch: int | None = None) -> dict:
    """Run (or resume) one training job. `stop_after_epoch` simulates a kill, for tests."""
    name = cfg["name"]
    if cfg["exp"].get("train") is False:
        raise ValueError(f"{cfg['exp']['id']} has no training; evaluate it instead")
    ck_dir = paths.checkpoints / name
    ck_dir.mkdir(parents=True, exist_ok=True)
    tc, ft = cfg["train"], cfg["exp"].get("finetune") or {}
    lr = ft.get("lr", cfg["model"].get("lr", tc["lr"]))  # fine-tune lr > model lr (extra models) > train.yaml
    max_epochs = ft.get("max_epochs", tc["max_epochs"])
    seed = cfg["seed"]

    cfg = resolve_residual(cfg, paths)
    data = prepare_data(cfg, paths)
    scale = data["scale"]
    Xtr, ytr, mtr = _tensors(data["train"], scale, device, cfg["model"])
    val = data["val"]
    use_bf16 = bool(tc["bf16"]) and device.startswith("cuda")

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_model(cfg["model"]).to(device)
    if cfg["exp"].get("init_from"):
        src = paths.checkpoints / run_name(cfg["exp"]["init_from"], model_id(cfg), seed) / "best.pt"
        model.load_state_dict(torch.load(src, map_location=device, weights_only=False)["model"])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=tc["weight_decay"])

    state = dict(epoch=0, best=float("inf"), bad=0, history=[], finished=False)
    last = ck_dir / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        state = {k: ck[k] for k in state}
        torch.set_rng_state(ck["rng_cpu"].cpu())  # map_location=cuda moves it to the GPU
        if ck["finished"]:
            return state
        print(f"resuming {name} from epoch {state['epoch']}", flush=True)

    meta = dict(cfg=cfg, scale=scale, area=cfg["exp"]["train_area"], n_train=len(Xtr))
    t_start, n, bs = time.time(), len(Xtr), tc["batch_size"]
    if state["epoch"] == 0 and not state["history"] and cfg["model"].get("residual_k"):
        # Residual models start equal to the mean baseline (or, in E4, to the E1 model): score that
        # state as epoch 0, so training is kept only where it beats it on validation.
        val_mae = masked_mae_mm(predict_mm(model, W.model_input(val, cfg["model"]), scale, device), val["y"], val["y_mask"])
        state["best"] = val_mae
        state["history"].append(dict(epoch=0, train_loss=None, val_mae_mm=val_mae))
        _atomic_save(dict(model=model.state_dict(), epoch=0, val_mae=val_mae, **meta), ck_dir / "best.pt")
        print(f"{name} epoch 0 (untrained) val_mae {val_mae:.3f} mm", flush=True)
    while state["epoch"] < max_epochs and not state["finished"]:
        epoch = state["epoch"]
        model.train()
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed * 100_003 + epoch)).to(device)
        total = 0.0
        for i in range(0, n, bs):
            idx = perm[i : i + bs]
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                pred = model(Xtr[idx])
            loss = huber_masked(pred, ytr[idx], mtr[idx], tc["huber_delta"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        val_mae = masked_mae_mm(predict_mm(model, W.model_input(val, cfg["model"]), scale, device), val["y"], val["y_mask"])
        state["history"].append(dict(epoch=epoch + 1, train_loss=total / n, val_mae_mm=val_mae))
        state["epoch"] = epoch + 1
        if val_mae < state["best"]:
            state["best"], state["bad"] = val_mae, 0
            _atomic_save(dict(model=model.state_dict(), epoch=state["epoch"], val_mae=val_mae, **meta), ck_dir / "best.pt")
        else:
            state["bad"] += 1
        state["finished"] = state["bad"] >= tc["patience"] or state["epoch"] >= max_epochs
        _atomic_save(dict(model=model.state_dict(), opt=opt.state_dict(), rng_cpu=torch.get_rng_state(), **state, **meta), last)
        print(f"{name} epoch {state['epoch']} loss {total / n:.4f} val_mae {val_mae:.3f} mm", flush=True)
        if stop_after_epoch and state["epoch"] >= stop_after_epoch and not state["finished"]:
            return state

    paths.metrics.mkdir(parents=True, exist_ok=True)
    (paths.metrics / f"{name}_train.json").write_text(json.dumps(dict(
        run=name, seed=seed, scale=scale, n_train=n, n_val=len(val["y"]), best_val_mae_mm=state["best"],
        epochs=state["epoch"], history=state["history"], seconds=round(time.time() - t_start, 1),
        config={k: v for k, v in cfg.items()},
    ), indent=1, default=str))
    return state


def overfit_one_batch(cfg: dict, paths: Paths, device: str = "cpu", steps: int = 300) -> float:
    """Debug check: the model must be able to memorise 64 windows."""
    cfg = resolve_residual(cfg, paths)
    data = prepare_data(cfg, paths)
    X, y, m = _tensors(W.rescale(data["train"], data["scale"]), data["scale"], device, cfg["model"])
    X, y, m = X[:64], y[:64], m[:64]
    torch.manual_seed(cfg["seed"])
    model = build_model(cfg["model"]).to(device)
    # No dropout (pure memorisation test), but stay in train mode: cuDNN LSTM backward refuses eval mode.
    model.train()
    for mod in model.modules():
        if isinstance(mod, torch.nn.Dropout):
            mod.p = 0.0
        elif isinstance(mod, torch.nn.RNNBase):
            mod.dropout = 0.0
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"], weight_decay=0)
    for s in range(steps):
        loss = huber_masked(model(X), y, m, cfg["train"]["huber_delta"])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if s % 50 == 0 or s == steps - 1:
            print(f"step {s} loss {loss.item():.5f}", flush=True)
    return float(loss.item())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True)
    ap.add_argument("--model", required=True, choices=[*MODELS, *EXTRA_MODELS])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--overfit", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    ov = {"smoke_epochs": load_yaml(CONFIGS / "synthetic.yaml")["epochs"]} if a.synthetic else {}
    cfg = run_cfg(a.exp, a.model, a.seed, ov)
    paths = get_paths(a.synthetic)
    if a.overfit:
        final = overfit_one_batch(cfg, paths, a.device)
        raise SystemExit(0 if final < 0.05 else f"overfit failed: loss {final:.4f}")
    train(cfg, paths, a.device)


if __name__ == "__main__":
    main()
