"""Five baselines (plan step 6). All work on relative displacement in mm (last value = 0)."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge

HORIZONS = np.array([1, 2, 3, 8, 15])
STEP_DAYS = 12
PARAMS = {
    "persistence": [None],
    "linear": [6, 15, 30],
    "mean": [3, 6, 12],
    "ridge": [0.1, 1.0, 10.0],
    "trend_seasonal": [None],
}


def _rel(X: np.ndarray, scale: float) -> np.ndarray:
    return X[:, :, 0].astype(np.float64) * scale


def persistence(rel: np.ndarray) -> np.ndarray:
    return np.zeros((len(rel), len(HORIZONS)))


def _fit_predict(rel: np.ndarray, design_fit: np.ndarray, design_pred: np.ndarray) -> np.ndarray:
    coef, *_ = np.linalg.lstsq(design_fit, rel.T, rcond=None)  # (k, n)
    return (design_pred @ coef).T


def linear(rel: np.ndarray, k: int) -> np.ndarray:
    """Least-squares line through the last k values, extrapolated to each horizon."""
    t = np.arange(-(k - 1), 1, dtype=np.float64)
    fit = np.column_stack([np.ones(k), t])
    pred = np.column_stack([np.ones(len(HORIZONS)), HORIZONS.astype(np.float64)])
    return _fit_predict(rel[:, -k:], fit, pred)


def mean_last(rel: np.ndarray, m: int) -> np.ndarray:
    return np.repeat(rel[:, -m:].mean(axis=1, keepdims=True), len(HORIZONS), axis=1)


def ses(rel: np.ndarray, alpha: float) -> np.ndarray:
    """Simple exponential smoothing over the input window; flat forecast of the last level."""
    level = rel[:, 0].copy()
    for t in range(1, rel.shape[1]):
        level = alpha * rel[:, t] + (1 - alpha) * level
    return np.repeat(level[:, None], len(HORIZONS), axis=1)


def _seasonal_design(t: np.ndarray) -> np.ndarray:
    w = 2 * np.pi * STEP_DAYS / 365.25  # one cycle per year, per step
    return np.column_stack([np.ones_like(t), t, np.sin(w * t), np.cos(w * t), np.sin(2 * w * t), np.cos(2 * w * t)])


def trend_seasonal(rel: np.ndarray) -> np.ndarray:
    """Linear trend plus annual and half-year cycles fitted on the whole input window."""
    n = rel.shape[1]
    t = np.arange(-(n - 1), 1, dtype=np.float64)
    return _fit_predict(rel, _seasonal_design(t), _seasonal_design(HORIZONS.astype(np.float64)))


class RidgeBaseline:
    """Ridge on the 30-step relative input, one multi-output fit on masked training targets."""

    def __init__(self, alpha: float):
        self.alpha = alpha
        self.models: list[Ridge] = []

    def fit(self, rel: np.ndarray, y: np.ndarray, mask: np.ndarray) -> "RidgeBaseline":
        self.models = []
        for j in range(y.shape[1]):
            m = mask[:, j]
            self.models.append(Ridge(alpha=self.alpha).fit(rel[m], y[m, j]))
        return self

    def predict(self, rel: np.ndarray) -> np.ndarray:
        return np.column_stack([m.predict(rel) for m in self.models])


def masked_mae(pred: np.ndarray, y: np.ndarray, mask: np.ndarray, cols=slice(0, 3)) -> float:
    err = np.abs(pred - y)[:, cols]
    m = mask[:, cols]
    return float(err[m].mean())


def run_baselines(train: dict, val: dict, test: dict | None = None, params: dict | None = None) -> dict:
    """Pick each family's setting on validation MAE (main horizons), then score all splits.

    Returns {family: {param, val_mae, preds: {split: (n,5)}}} plus the overall best family.
    `params` replaces the locked grid `PARAMS` (post-hoc checks only; families as in PARAMS, plus "ses").
    """
    params_by_fam = PARAMS if params is None else params
    scale = float(train["scale"])
    rels = {"train": _rel(train["X"], scale), "val": _rel(val["X"], scale)}
    splits = {"val": val}
    if test is not None:
        rels["test"] = _rel(test["X"], scale)
        splits["test"] = test
    out = {}
    for fam, grid in params_by_fam.items():
        best = None
        for p in grid:
            if fam == "ridge":
                model = RidgeBaseline(p).fit(rels["train"], train["y"], train["y_mask"])
                predict = model.predict
            elif fam == "persistence":
                predict = persistence
            elif fam == "linear":
                predict = lambda r, p=p: linear(r, p)
            elif fam == "mean":
                predict = lambda r, p=p: mean_last(r, p)
            elif fam == "ses":
                predict = lambda r, p=p: ses(r, p)
            else:
                predict = trend_seasonal
            val_mae = masked_mae(predict(rels["val"]), val["y"], val["y_mask"])
            if best is None or val_mae < best["val_mae"]:
                best = {"param": p, "val_mae": val_mae, "predict": predict}
        out[fam] = {
            "param": best["param"],
            "val_mae": best["val_mae"],
            "preds": {s: best["predict"](rels[s]) for s in splits},
        }
    out["_best"] = min(params_by_fam, key=lambda f: out[f]["val_mae"])
    return out