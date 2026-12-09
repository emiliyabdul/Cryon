"""MOMENT frozen embeddings (plan sections 7 and 16.3). momentfm, AutonLab/MOMENT-1-large.

    python -m cryon.fm.moment embed --context 256 30     # GPU: cache embeddings of all splits
    python -m cryon.fm.heads --extractor moment256 moment30 --split val

MOMENT reads 512 steps. `moment256` (headline) feeds the last 256 real steps from the cube (relative to the
window's last value; `input_mask` = 0 where the series has no value yet); `moment30` feeds the 30-step
context left-padded with zeros (mask 0 on the padding), the variant of the first plan.
Cache: data/processed/fm/moment<L>_<area>_<split>.npz (float16, gitignored).
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from ..config import Paths, get_paths, run_tag
from ..train import select
from . import common as C
from .data import context_mm, long_context_mm
from .heads import cache_path, train_index

MODEL_ID = "AutonLab/MOMENT-1-large"
SEQ_LEN = 512


def pad(ctx: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    """(n, L) with NaN for missing -> x (n, 1, 512) right-aligned, input_mask (n, 512) = 1 on real values."""
    n, L = ctx.shape
    ok = np.isfinite(ctx)
    x = torch.zeros(n, 1, SEQ_LEN)
    m = torch.zeros(n, SEQ_LEN)
    x[:, 0, SEQ_LEN - L :] = torch.from_numpy(np.where(ok, ctx, 0.0).astype(np.float32))
    m[:, SEQ_LEN - L :] = torch.from_numpy(ok.astype(np.float32))
    return x, m


def load_moment(device: str):
    from momentfm import MOMENTPipeline
    m = MOMENTPipeline.from_pretrained(MODEL_ID, model_kwargs={"task_name": "embedding"})
    m.init()
    return m.to(device).eval()


@torch.no_grad()
def embed(model, ctx: np.ndarray, device: str, bs: int = 512) -> np.ndarray:
    out = []
    for i in range(0, len(ctx), bs):
        x, m = pad(ctx[i : i + bs])
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
            e = model(x_enc=x.to(device), input_mask=m.to(device)).embeddings
        out.append(e.float().cpu().numpy().astype(np.float16))
    return np.concatenate(out)


def embed_all(paths: Paths, contexts: list[int], device: str, limit: int | None = None) -> None:
    model = None
    for L in contexts:
        for area in C.AREAS:
            cube = C.cube(paths, area) if L != 30 else None
            for split in ("train", "val", "test"):
                out = cache_path(paths, f"moment{L}", area, split)
                if out.exists():
                    print(f"{out.name}: cached", flush=True)
                    continue
                d = C.load(paths, area, split, limit)
                idx = train_index(len(d["X"])) if split == "train" else np.arange(len(d["X"]))
                d = select(d, np.isin(np.arange(len(d["X"])), idx))
                ctx = context_mm(d) if L == 30 else long_context_mm(cube, d, L)
                model = model or load_moment(device)
                store: dict = {}
                with C.cost(store, "embed", len(ctx)):
                    e = embed(model, ctx, device)
                out.parent.mkdir(parents=True, exist_ok=True)
                np.savez(out, emb=e, idx=idx, cost=json.dumps(store),
                         params_m=sum(p.numel() for p in model.parameters()) / 1e6)
                print(f"{out.name}: {e.shape} {store['embed']}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["embed"])
    ap.add_argument("--context", type=int, nargs="+", default=[256, 30])
    ap.add_argument("--limit", type=int, help="smoke runs: at most this many windows per file")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    C.SMOKE = bool(a.limit)
    paths = get_paths(a.synthetic)
    print(f"run: {run_tag() or 'v1'}  device: {a.device}", flush=True)
    embed_all(paths, a.context, a.device, a.limit)


if __name__ == "__main__":
    main()
