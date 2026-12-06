"""Config loading, run naming and filesystem layout."""
from __future__ import annotations

import copy
import os
from dataclasses import dataclass
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
CONFIGS = REPO / "configs"

MODELS = ("cnn", "lstm")
EXTRA_MODELS = ("cnn_res", "lstm_res", "cnn_sp", "lstm_sp")  # extra experiments, not in the plan: residual on the mean baseline (+ neighbour input for *_sp)


def load_yaml(path: str | Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f) or {}


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


@dataclass(frozen=True)
class Paths:
    """Where one pipeline instance reads and writes. Real runs use the repo root."""

    root: Path
    splits: Path

    @property
    def raw(self) -> Path:
        return self.root / "data" / "raw"

    @property
    def processed(self) -> Path:
        return self.root / "data" / "processed"

    @property
    def checkpoints(self) -> Path:
        return self.root / "checkpoints"

    @property
    def metrics(self) -> Path:
        return self.root / "results" / "metrics"

    @property
    def figures(self) -> Path:
        return self.root / "results" / "figures"

    def ensure(self) -> "Paths":
        for p in (self.raw, self.processed, self.checkpoints, self.metrics, self.figures, self.splits):
            p.mkdir(parents=True, exist_ok=True)
        return self


def run_tag() -> str:
    """Name of a separate real-data run from CRYON_RUN (e.g. v2), or '' for the main run in the repo root."""
    tag = os.environ.get("CRYON_RUN", "").strip()
    if tag and not tag.replace("_", "").replace("-", "").isalnum():
        raise SystemExit(f"CRYON_RUN={tag!r}: use letters, digits, - or _")
    return tag


def get_paths(synthetic: bool = False) -> Paths:
    """Main run: repo root (v1). CRYON_RUN=<tag>: runs/<tag>/ with its own data, splits, checkpoints, results."""
    if synthetic:
        root = REPO / "work" / "synthetic"
        return Paths(root, root / "splits")
    tag = run_tag()
    if tag:
        root = REPO / "runs" / tag
        return Paths(root, root / "splits")
    return Paths(REPO, CONFIGS / "splits")


def data_cfg() -> dict:
    return load_yaml(CONFIGS / "data.yaml")


def run_name(exp: str, model: str, seed: int) -> str:
    return f"{exp.upper()}_{model}_s{seed}"


def run_cfg(exp: str, model: str, seed: int, overrides: dict | None = None) -> dict:
    """Merge data + train + model + experiment configs for one run."""
    cfg = {
        "data": data_cfg(),
        "train": load_yaml(CONFIGS / "train.yaml"),
        "model": load_yaml(CONFIGS / "models" / f"{model}.yaml"),
        "exp": load_yaml(CONFIGS / "experiments" / f"{exp.lower()}.yaml"),
        "seed": seed,
        "name": run_name(exp, model, seed),
    }
    cfg = deep_merge(cfg, overrides or {})
    epochs = cfg.pop("smoke_epochs", None)  # tiny runs for the synthetic pipeline
    if epochs:
        cfg["train"].update(max_epochs=epochs, patience=min(cfg["train"]["patience"], 2), batch_size=256)
        if cfg["exp"].get("finetune"):
            cfg["exp"]["finetune"]["max_epochs"] = epochs
    return cfg
