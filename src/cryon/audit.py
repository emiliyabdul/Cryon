"""Data audit and Gate 1 (plan step 2).

    python -m cryon.audit                 # stats, noise, variogram -> results/metrics/audit.json
    python -m cryon.audit --gate          # after `cryon.pipeline --stage data`: Gate 1 pass/fail

Noise does not fail the gate: it is reported.
"""
from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import Paths, data_cfg, get_paths
from .io import RawArea, to_xy_km
from .split import Split, block_ids
from .windows import load_windows


def velocity_mm_yr(disp: np.ndarray, dates: np.ndarray) -> np.ndarray:
    """Per-pixel least-squares slope, ignoring NaN."""
    t = (dates - dates[0]) / np.timedelta64(1, "D") / 365.25
    v = np.full(len(disp), np.nan)
    for i, row in enumerate(disp):
        ok = ~np.isnan(row)
        if ok.sum() >= 3:
            v[i] = np.polyfit(t[ok], row[ok], 1)[0]
    return v


def noise_sigma(raw: RawArea, vel: np.ndarray, n_max: int = 3000, seed: int = 0) -> float:
    """Robust spread (mm) of detrended step-to-step changes on slow-moving pixels."""
    t = (raw.dates - raw.dates[0]) / np.timedelta64(1, "D") / 365.25
    slow = np.flatnonzero(~np.isnan(vel) & (np.abs(vel) <= np.nanmedian(np.abs(vel))))
    slow = np.random.default_rng(seed).permutation(slow)[:n_max]
    diffs = []
    for i in slow:
        ok = ~np.isnan(raw.disp[i])
        if ok.sum() < 10:
            continue
        res = raw.disp[i, ok] - np.polyval(np.polyfit(t[ok], raw.disp[i, ok], 1), t[ok])
        diffs.append(np.diff(res))
    d = np.concatenate(diffs)
    return float(1.4826 * np.median(np.abs(d - np.median(d))))


def variogram_range_km(x, y, v, n_pts: int = 3000, n_bins: int = 30, seed: int = 0) -> dict:
    """Empirical semivariogram of the velocity field; range = first lag reaching 95 % of the sill."""
    ok = ~np.isnan(v)
    idx = np.random.default_rng(seed).permutation(np.flatnonzero(ok))[:n_pts]
    xy, vv = np.column_stack([x[idx], y[idx]]), v[idx]
    i, j = np.triu_indices(len(idx), 1)
    h = np.hypot(*(xy[i] - xy[j]).T)
    g = 0.5 * (vv[i] - vv[j]) ** 2
    edges = np.linspace(0, np.percentile(h, 50), n_bins + 1)  # use lags up to half the median separation
    which = np.digitize(h, edges) - 1
    lag = 0.5 * (edges[1:] + edges[:-1])
    gamma = np.array([g[which == b].mean() if (which == b).any() else np.nan for b in range(n_bins)])
    sill = float(np.nanmedian(gamma[-n_bins // 4 :]))
    reach = np.flatnonzero(gamma >= 0.95 * sill)
    return {"range_km": float(lag[reach[0]]) if len(reach) else float(lag[-1]), "sill": sill,
            "lag_km": lag.tolist(), "gamma": gamma.tolist()}


def audit_area(raw: RawArea, cfg: dict, fig_dir) -> dict:
    steps = np.diff(raw.dates) / np.timedelta64(1, "D")
    valid_px = ~raw.water
    vel = velocity_mm_yr(raw.disp, raw.dates)
    x, y = to_xy_km(raw.lon, raw.lat, float(raw.lon.min()), float(raw.lat.min()))
    sigma = noise_sigma(raw, vel)
    absv = np.abs(vel[~np.isnan(vel)])
    horizons_days = np.array(cfg["horizons"]) * cfg["step_days"]
    expected = {f"h{h}": {"median_v_mm": float(np.median(absv) * d / 365.25),
                          "p90_v_mm": float(np.percentile(absv, 90) * d / 365.25)}
                for h, d in zip(cfg["horizons"], horizons_days)}
    vg = variogram_range_km(x, y, vel)
    plot_series(raw, fig_dir)
    return {
        "area": raw.name, "n_dates": len(raw.dates), "first_date": str(raw.dates[0]), "last_date": str(raw.dates[-1]),
        "step_days": {"min": float(steps.min()), "median": float(np.median(steps)), "max": float(steps.max()),
                      "n_gaps_over_step": int((steps > cfg["step_days"]).sum())},
        "n_pixels": int(len(raw.lon)), "n_valid_pixels": int(valid_px.sum()),
        "missing_frac_median": float(np.isnan(raw.disp[valid_px]).mean(1).mean()),
        "noise_sigma_mm": sigma, "abs_velocity_mm_yr": {"median": float(np.median(absv)), "p90": float(np.percentile(absv, 90))},
        "expected_motion_mm": expected,
        "noise_vs_motion": {k: v["p90_v_mm"] / sigma for k, v in expected.items()},
        "variogram": vg,
    }


def plot_series(raw: RawArea, fig_dir, n: int = 30) -> None:
    rng = np.random.default_rng(0)
    idx = rng.permutation(np.flatnonzero(~raw.water & (np.isnan(raw.disp).mean(1) < 0.5)))[:n]
    fig, ax = plt.subplots(figsize=(9, 4))
    for i in idx:
        ax.plot(raw.dates, raw.disp[i], lw=0.7, alpha=0.7)
    ax.set(title=f"Area {raw.name}: {len(idx)} pixel series (LOS, mm)", ylabel="mm")
    fig.tight_layout()
    fig.savefig(fig_dir / f"audit_series_{raw.name}.png", dpi=130)
    plt.close(fig)


def gate1(paths: Paths, cfg: dict) -> dict:
    """Both areas need >= 500 training windows and >= 25 blocks with >= 100 valid pixels."""
    g, out = cfg["gate1"], {"areas": {}}
    for area in ("A", "B"):
        sp = Split.load(paths.splits / f"{area}.json")
        from .io import Cube
        cube = Cube.load(paths.processed / f"cube_{area}.npz")
        n_train = len(load_windows(paths.processed, area, "train")["X"])
        _, counts = np.unique(block_ids(cube.x_km, cube.y_km, sp.block_km), return_counts=True)
        n_blocks = int((counts >= g["min_valid_pixels_per_block"]).sum())
        out["areas"][area] = {
            "train_windows": n_train, "train_windows_ok": n_train >= g["min_train_windows"],
            "blocks_with_enough_pixels": n_blocks, "blocks_ok": n_blocks >= g["min_blocks"],
            "block_km": sp.block_km,
        }
    out["pass"] = all(a["train_windows_ok"] and a["blocks_ok"] for a in out["areas"].values())
    (paths.metrics / "gate1.json").write_text(json.dumps(out, indent=1))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--gate", action="store_true")
    a = ap.parse_args()
    paths, cfg = get_paths(a.synthetic).ensure(), data_cfg()
    if a.gate:
        res = gate1(paths, cfg)
        print(json.dumps(res, indent=1))
        raise SystemExit(0 if res["pass"] else 1)
    res = {"areas": {}}
    for area in ("A", "B"):
        res["areas"][area] = audit_area(RawArea.load(paths.raw / f"{area}.npz"), cfg, paths.figures)
    rng = max(v["variogram"]["range_km"] for v in res["areas"].values())
    res["block_km"] = 10 if rng > 5 else cfg["split"]["block_km"]
    res["smoothing_check"] = "MANUAL: read the product documents for smoothing that uses later dates"
    (paths.metrics / "audit.json").write_text(json.dumps(res, indent=1))
    for k, v in res["areas"].items():
        print(k, f"dates={v['n_dates']} valid_px={v['n_valid_pixels']} noise={v['noise_sigma_mm']:.2f}mm "
                 f"variogram_range={v['variogram']['range_km']:.1f}km")
    print("block_km:", res["block_km"])


if __name__ == "__main__":
    main()
