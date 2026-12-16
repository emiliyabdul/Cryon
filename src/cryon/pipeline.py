"""Run the CPU stages in order. On real data, stop after `data` and inspect the audit first.

    python -m cryon.pipeline --synthetic                 # whole thing on fake data, tiny runs
    python -m cryon.pipeline --stage data                # real data: preprocess, split, windows
    python -m cryon.pipeline --stage train --device cpu  # real runs normally go through jobs/*.sh
"""
from __future__ import annotations

import argparse
import json

import torch

from . import windows as W
from .config import CONFIGS, MODELS, Paths, data_cfg, get_paths, load_yaml, run_cfg
from .evaluate import EXPERIMENTS, claims, evaluate_baselines, evaluate_run, results_table
from .io import Cube, RawArea
from .preprocess import preprocess
from .split import make_split
from .synthetic import make_synthetic
from .train import train

TRAIN_ORDER = ("E1", "E2", "E4", "E5")  # E4 needs E1; E3 is evaluation only


def stage_data(paths: Paths, cfg: dict, synthetic: bool) -> None:
    raw = make_synthetic(paths.raw) if synthetic else {a: RawArea.load(paths.raw / f"{a}.npz") for a in ("A", "B")}
    audit = paths.metrics / "audit.json"
    block_km = json.loads(audit.read_text()).get("block_km") if audit.exists() else None
    thr, tables = None, {}
    for area in ("A", "B"):  # the quality cut-off is fitted on A and reused on B
        cube, table, thr = preprocess(raw[area], cfg, thr)
        cube.save(paths.processed / f"cube_{area}.npz")
        split, blocks, set_id = make_split(area, cube, cfg, block_km)
        split.save(paths.splits / f"{area}.json")
        tables[area] = table + [{"step": "kept after buffer", "kept": int((set_id >= 0).sum())}]
        wins = W.build_area(cube, split, blocks, set_id, cfg, paths.processed)
        tables[area].append({"step": "windows train/val/test", "kept": {k: len(v["X"]) for k, v in wins.items()}})
        print(area, tables[area][-2:], flush=True)
    (paths.metrics / "keep_counts.json").write_text(json.dumps(tables, indent=1))


def stage_train(paths, models, seeds, device, overrides) -> None:
    for exp in TRAIN_ORDER:
        for m in models:
            for s in seeds:
                train(run_cfg(exp, m, s, overrides), paths, device)


def stage_eval(paths, models, seeds, split, device, overrides) -> None:
    final = split == "test"
    for area in ("A", "B"):
        evaluate_baselines(area, paths, final=final)
    for exp in EXPERIMENTS:
        for m in models:
            for s in seeds:
                evaluate_run(exp, m, s, split, paths, device, final, overrides)
    (paths.metrics / f"results_{split}.json").write_text(json.dumps(results_table(paths, models, seeds, split), indent=1))
    if final:
        (paths.metrics / "claims.json").write_text(json.dumps({m: claims(paths, m, seeds, "test") for m in models}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["data", "train", "eval", "all"], default="all")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--final", action="store_true", help="score the test split (once, settings locked)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    paths = get_paths(a.synthetic).ensure()
    cfg = data_cfg()
    models, seeds, overrides = list(MODELS), load_yaml(CONFIGS / "train.yaml")["seeds"], {}
    if a.synthetic:
        syn = load_yaml(CONFIGS / "synthetic.yaml")
        seeds, overrides = syn["seeds"], {"smoke_epochs": syn["epochs"]}
        cfg["windows"]["max_pixels_per_block"] = syn["max_pixels_per_block"]
    if a.stage in ("data", "all"):
        stage_data(paths, cfg, a.synthetic)
    if a.stage in ("train", "all"):
        stage_train(paths, models, seeds, a.device, overrides)
    if a.stage in ("eval", "all"):
        stage_eval(paths, models, seeds, "val", a.device, overrides)
        if a.synthetic or a.final:
            stage_eval(paths, models, seeds, "test", a.device, overrides)


if __name__ == "__main__":
    main()
