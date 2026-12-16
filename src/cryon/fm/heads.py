"""Small heads on frozen foundation-model embeddings (plan sections 7 and 16.3).

    python -m cryon.fm.heads --extractor moment256 moment30 chronos2emb30 chronos2emb120 --split val
    python -m cryon.fm.heads --extractor ... --split test --final      # once, at the end

Embeddings are cached by `fm.moment embed` and `fm.chronos2 embed` in
data/processed/fm/<extractor>_<area>_<split>.npz (emb float16, idx = rows of the window file).
Features = embedding + log(1 + std of the context in mm) (instance normalisation inside the models removes
the amplitude), standardised with the training mean and std. Heads predict the five targets divided by the
training area's `scale` (as `cryon.train` does): an MLP (3 seeds, early stopping on validation MAE h1-3) and a
ridge per horizon (alpha chosen on validation). E3 applies the A heads to B embeddings unchanged.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..config import Paths, get_paths, run_tag
from ..train import huber_masked, masked_mae_mm, select
from . import common as C
from .data import context_mm

N_TRAIN = 200_000
ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0)  # embeddings are highly collinear: strong penalties too
SEEDS = (0, 1, 2)
HEAD = {"hidden": 256, "dropout": 0.1, "lr": 1e-3, "batch": 1024, "max_epochs": 50, "patience": 5, "delta": 1.0}
EXTRACTORS = ("moment256", "moment30", "chronos2emb30", "chronos2emb120")


def train_index(n: int) -> np.ndarray:
    """Training rows embedded: all, or a seeded subsample of N_TRAIN (same rows for every extractor)."""
    if n <= N_TRAIN:
        return np.arange(n)
    return np.sort(np.random.default_rng(42).choice(n, N_TRAIN, replace=False))


def cache_path(paths: Paths, extractor: str, area: str, split: str) -> Path:
    return paths.processed / ("fm_smoke" if C.SMOKE else "fm") / f"{extractor}_{area}_{split}.npz"


def features(paths: Paths, extractor: str, area: str, split: str, limit: int | None = None):
    """(X features, windows of the embedded rows, cache info)."""
    z = np.load(cache_path(paths, extractor, area, split))
    d = C.load(paths, area, split, limit)
    keep = np.zeros(len(d["X"]), bool)
    keep[z["idx"]] = True
    d = select(d, keep)
    std = np.log1p(context_mm(d).std(1, keepdims=True))
    info = {"embed_cost": json.loads(str(z["cost"])), "params_m": float(z["params_m"])}
    return np.concatenate([z["emb"].astype(np.float32), std], axis=1), d, info


class Mlp(torch.nn.Module):
    def __init__(self, n_in: int, hidden: int, dropout: float):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(n_in, hidden), torch.nn.GELU(),
                                       torch.nn.Dropout(dropout), torch.nn.Linear(hidden, 5))

    def forward(self, x):
        return self.net(x)


@torch.no_grad()
def mlp_predict(net: Mlp, X: np.ndarray, device: str, bs: int = 8192) -> np.ndarray:
    net.eval()
    return np.concatenate([net(torch.from_numpy(X[i : i + bs]).to(device)).cpu().numpy()
                           for i in range(0, len(X), bs)])


def train_mlp(Xtr, dtr, Xva, dva, scale: float, seed: int, device: str) -> tuple[Mlp, dict]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Mlp(Xtr.shape[1], HEAD["hidden"], HEAD["dropout"]).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=HEAD["lr"], weight_decay=1e-4)
    xt = torch.from_numpy(Xtr).to(device)
    yt = torch.from_numpy((dtr["y"] / scale).astype(np.float32)).to(device)
    mt = torch.from_numpy(dtr["y_mask"].astype(np.float32)).to(device)
    best, bad, state, curve = np.inf, 0, None, []
    for _ in range(HEAD["max_epochs"]):
        net.train()
        for b in np.array_split(rng.permutation(len(Xtr)), max(1, len(Xtr) // HEAD["batch"])):
            loss = huber_masked(net(xt[b]), yt[b], mt[b], HEAD["delta"])
            opt.zero_grad()
            loss.backward()
            opt.step()
        mae = masked_mae_mm(mlp_predict(net, Xva, device) * scale, dva["y"], dva["y_mask"])
        curve.append(float(mae))
        if mae < best:
            best, bad, state = mae, 0, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= HEAD["patience"]:
                break
    net.load_state_dict(state)
    return net, {"best_val_mae_main": float(best), "epochs": len(curve), "curve": curve}


def ridge_predict(W: dict, X: np.ndarray) -> np.ndarray:
    return X @ W["coef"].T + W["intercept"]


def fit_ridge(Xtr, dtr, Xva, dva, scale: float) -> tuple[dict, dict]:
    """Ridge per horizon on rows where that target is scored; alpha chosen on validation."""
    from sklearn.linear_model import Ridge
    best = None
    for alpha in ALPHAS:
        fits = [Ridge(alpha=alpha).fit(Xtr[dtr["y_mask"][:, h]], dtr["y"][dtr["y_mask"][:, h], h] / scale)
                for h in range(5)]
        W = {"coef": np.stack([f.coef_ for f in fits]).astype(np.float32),
             "intercept": np.array([f.intercept_ for f in fits], np.float32)}
        mae = masked_mae_mm(ridge_predict(W, Xva) * scale, dva["y"], dva["y_mask"])
        if best is None or mae < best[1]:
            best = ({**W, "alpha": np.float32(alpha)}, mae)
    return best[0], {"alpha": float(best[0]["alpha"]), "val_mae_main": float(best[1])}


def heads_dir(paths: Paths, extractor: str) -> Path:
    return C.ckpt_dir(paths) / f"heads_{extractor}"


def train_heads(paths: Paths, extractor: str, device: str, limit: int | None = None) -> None:
    out = heads_dir(paths, extractor)
    out.mkdir(parents=True, exist_ok=True)
    for area in C.AREAS:
        Xtr, dtr, info = features(paths, extractor, area, "train", limit)
        Xva, dva, _ = features(paths, extractor, area, "val", limit)
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        Xtr, Xva = (Xtr - mu) / sd, (Xva - mu) / sd
        scale = float(dtr["scale"])
        np.savez(out / f"norm_{area}.npz", mu=mu, sd=sd, scale=scale)
        W, rlog = fit_ridge(Xtr, dtr, Xva, dva, scale)
        np.savez(out / f"ridge_{area}.npz", **W)
        logs = {"ridge": rlog, "embed_params_m": info["params_m"], "embed_cost": info["embed_cost"]}
        for seed in SEEDS:
            store: dict = {}
            with C.cost(store, "fit", len(Xtr)):
                net, log = train_mlp(Xtr, dtr, Xva, dva, scale, seed, device)
            torch.save({"state": net.state_dict(), "n_in": Xtr.shape[1]}, out / f"mlp_{area}_s{seed}.pt")
            logs[f"mlp_s{seed}"] = {**log, "cost": store,
                                    "trainable_params_m": sum(p.numel() for p in net.parameters()) / 1e6}
        (out / f"log_{area}.json").write_text(json.dumps(logs, indent=1))


def score_heads(paths: Paths, extractor: str, split: str, device: str, limit: int | None = None) -> None:
    out = heads_dir(paths, extractor)
    feats = {a: features(paths, extractor, a, split, limit) for a in C.AREAS}
    for train_area in C.AREAS:
        nz = np.load(out / f"norm_{train_area}.npz")
        scale = float(nz["scale"])
        log = json.loads((out / f"log_{train_area}.json").read_text())
        W = dict(np.load(out / f"ridge_{train_area}.npz"))
        for exp, area in ([("E1", "A"), ("E3", "B")] if train_area == "A" else [("E2", "B")]):
            X, d, _ = feats[area]
            X = (X - nz["mu"]) / nz["sd"]
            base = {"extractor": extractor, "embed_params_m": log["embed_params_m"],
                    "embed_cost": log["embed_cost"], "train_area": train_area}
            C.write_metrics(paths, exp, f"{extractor}_ridge", 0, split, area, ridge_predict(W, X) * scale, d,
                            {**base, "alpha": float(W["alpha"])})
            for seed in SEEDS:
                ck = torch.load(out / f"mlp_{train_area}_s{seed}.pt", map_location=device)
                net = Mlp(ck["n_in"], HEAD["hidden"], HEAD["dropout"]).to(device)
                net.load_state_dict(ck["state"])
                store: dict = {}
                with C.cost(store, "predict", len(X)):
                    pred = mlp_predict(net, X, device) * scale
                ml = log[f"mlp_s{seed}"]
                C.write_metrics(paths, exp, f"{extractor}_mlp", seed, split, area, pred, d,
                                {**base, "cost": store, "train_cost": ml["cost"], "epochs": ml["epochs"],
                                 "trainable_params_m": ml["trainable_params_m"]})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--extractor", nargs="+", default=list(EXTRACTORS), choices=EXTRACTORS)
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--limit", type=int, help="smoke runs: at most this many windows per file")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    C.guard(a.split, a.final)
    C.SMOKE = bool(a.limit)
    paths = get_paths(a.synthetic)
    print(f"run: {run_tag() or 'v1'}  device: {a.device}", flush=True)
    for ex in a.extractor:
        if a.split == "val":
            train_heads(paths, ex, a.device, a.limit)
        score_heads(paths, ex, a.split, a.device, a.limit)


if __name__ == "__main__":
    main()
