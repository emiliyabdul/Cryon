"""Export the demo data: pixels, series, forecasts and meta (plan step 8).

    python -m cryon.predict [--synthetic] [--out app/backend/data]

Forecast model: the E1 network (trained on area A) with the lowest validation MAE, among
the planned models and the extra residual/spatial ones that have been trained.
It is shown for both areas; for B it is the transferred, un-tuned model.
The band is the 90th percentile of absolute validation errors per horizon.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import baselines as B
from . import windows as W
from .audit import velocity_mm_yr
from .config import CONFIGS, EXTRA_MODELS, MODELS, REPO, Paths, data_cfg, get_paths, load_yaml, run_name
from .io import Cube
from .train import load_checkpoint, predict_mm

DISCLAIMER = ("Screening and prioritisation only; not a substitute for GNSS, field inspection, engineering "
              "assessment or official hazard monitoring. Cryon does not predict earthquakes, eruptions or "
              "infrastructure failure.")
ATTRIBUTION = {
    "flatsim": ("Ground-motion time series: CNES / FLATSIM (GEODES, CC BY-NC 4.0), derived from Copernicus "
                "Sentinel-1 data. Non-commercial use only."),
    "licsar": ("Interferograms: COMET-LiCSAR (contains modified Copernicus Sentinel-1 data analysed by COMET); "
               "time series inverted by Cryon. Non-commercial research use."),
}
ATTRIBUTION["synthetic"] = ATTRIBUTION["flatsim"]  # the demo layout as it will look on FLATSIM
LOS_NOTE = {
    "flatsim": ("Values are along the satellite line of sight (LOS), not vertical. Positive/negative sign "
                "convention follows the product; check units before use."),
    "licsar": ("Values are along the satellite line of sight (LOS), not vertical, in mm relative to the first "
               "date. Positive = towards the satellite (uplift or westward motion on this ascending, east-looking track)."),
}
LOS_NOTE["synthetic"] = LOS_NOTE["flatsim"]


def highpass_note(paths: Paths) -> str:
    """Extra LOS note when cryon.licsar applied the per-date spatial high-pass (v2), else ''."""
    man = paths.raw / "licsar_manifest.json"
    r = json.loads(man.read_text()).get("settings", {}).get("highpass_km") if man.exists() else None
    if not r:
        return ""
    return (f" On each date the mean of the pixels within {r:g} km was subtracted to remove atmospheric delay, "
            f"so values show motion relative to the surroundings; regional motion wider than about {r:g} km is not shown.")


def data_source(paths: Paths) -> str:
    """'licsar' when the raw areas came from cryon.licsar, else 'flatsim'."""
    return "licsar" if (paths.raw / "licsar_manifest.json").exists() else "flatsim"


BAND_Q = 0.90


def inputs_at(cube: Cube, t0: int, cfg: dict, neigh: np.ndarray | None = None):
    """Window inputs at origin t0 for every pixel: X (n,30,2) in mm, d_last, usable mask,
    and Xn (n,30,1) in mm when the neighbour series is given (spatial models), else None."""
    Wn = cfg["window"]
    inp = cube.disp[:, t0 - Wn + 1 : t0 + 1]
    fl = cube.filled[:, t0 - Wn + 1 : t0 + 1]
    ok = ~np.isnan(inp).any(1) & (W.max_true_run(fl) <= cfg["filter"]["max_filled_run"])
    d_last = np.where(ok, inp[:, -1], 0.0)
    X = np.stack([np.nan_to_num(inp) - d_last[:, None], fl.astype(np.float32)], axis=2).astype(np.float32)
    Xn = None
    if neigh is not None:  # same construction as windows.build_set
        nin = neigh[:, t0 - Wn + 1 : t0 + 1]
        nin = np.where(np.isfinite(nin), nin, np.nan_to_num(inp))
        Xn = (nin - nin[:, -1:])[:, :, None].astype(np.float32)
    return X, d_last.astype(np.float32), ok, Xn


def pick_model(paths: Paths, seeds: list[int], device: str):
    best = None
    for m in (*MODELS, *EXTRA_MODELS):
        for s in seeds:
            p = paths.checkpoints / run_name("E1", m, s) / "best.pt"
            if p.exists():
                v = torch.load(p, map_location="cpu", weights_only=False)["val_mae"]
                if best is None or v < best[0]:
                    best = (v, m, s, p)
    if best is None:
        raise SystemExit("no E1 checkpoints found: train first")
    net, ck = load_checkpoint(best[3], device)
    return net, ck, {"type": best[1], "seed": best[2], "val_mae_mm": float(best[0])}


def export(paths: Paths, out: Path, seeds: list[int], synthetic: bool, device: str = "cpu") -> dict:
    cfg = data_cfg()
    hs = np.array(cfg["horizons"])
    net, ck, model_info = pick_model(paths, seeds, device)
    scale = float(ck["scale"])
    out.mkdir(parents=True, exist_ok=True)
    pix_rows, pred_rows, band, base_best = [], [], {}, {}
    for area in ("A", "B"):
        cube = Cube.load(paths.processed / f"cube_{area}.npz")
        wins = {s: W.rescale(W.load_windows(paths.processed, area, s), scale) for s in ("train", "val", "test")}
        # validation error band, per horizon
        err = np.abs(predict_mm(net, W.model_input(wins["val"], ck["cfg"]["model"]), scale, device) - wins["val"]["y"])
        m = wins["val"]["y_mask"]
        band[area] = [float(np.quantile(err[:, j][m[:, j]], BAND_Q)) for j in range(len(hs))]
        # pixels in the demo = every pixel that went into some split
        split_of = {int(p): s for s in ("train", "val", "test") for p in np.unique(wins[s]["pixel_id"])}
        rows = np.flatnonzero(np.isin(cube.pixel_id, list(split_of)))
        sub = cube.subset(rows)
        G = len(cube.dates)
        mcfg = ck["cfg"]["model"]
        neigh = None
        if mcfg.get("spatial"):
            wc = cfg["windows"]
            neigh = W.neighbour_series(cube, wc["neigh_inner_km"], wc["neigh_outer_km"])[rows]
        np.savez_compressed(out / f"series_{area}.npz", pixel_id=sub.pixel_id, dates=sub.dates,
                            disp=sub.disp, filled=sub.filled.astype(np.uint8))

        vel = velocity_mm_yr(sub.disp, sub.dates)
        q_hi, q_lo = np.quantile(sub.quality, [2 / 3, 1 / 3])
        flag = np.where(sub.quality >= q_hi, "high", np.where(sub.quality >= q_lo, "medium", "low"))
        filled_frac = sub.filled.mean(1)
        reliable = (flag == "high") & (filled_frac <= 0.1)
        pix_rows.append(pd.DataFrame({
            "area": area, "pixel_id": sub.pixel_id, "lon": sub.lon, "lat": sub.lat, "velocity_mm_yr": vel,
            "quality": sub.quality, "quality_flag": flag, "filled_frac": filled_frac, "reliable": reliable,
            "split": [split_of[int(p)] for p in sub.pixel_id]}))

        # baseline = best family on validation; refit on train, apply to the export windows
        for kind, t0 in (("backtest", G - 1 - int(hs.max())), ("forecast", G - 1)):
            X, d_last, ok, Xn = inputs_at(sub, t0, cfg, neigh)
            if not ok.any():
                continue
            Xs = X.copy()
            Xs[:, :, 0] /= scale
            model_in = W.model_input({"X": Xs, "Xn": Xn / scale if Xn is not None else None}, mcfg)
            pred = predict_mm(net, model_in, scale, device)
            res = B.run_baselines(wins["train"], wins["val"], {"X": Xs, "scale": np.float32(scale)})
            fam = res["_best"]
            base_best[area] = {"family": fam, "param": res[fam]["param"]}
            base = res[fam]["preds"]["test"]
            t_dates = sub.dates[t0] + (hs * cfg["step_days"]).astype("timedelta64[D]")
            idx = np.flatnonzero(ok)
            for j, h in enumerate(hs):
                obs = np.full(len(sub.pixel_id), np.nan)
                if kind == "backtest":
                    tgt = sub.disp[:, t0 + h]
                    obs = np.where(~sub.filled[:, t0 + h], tgt - d_last, np.nan)
                band_j = band[area][j]
                pred_rows.append(pd.DataFrame({
                    "area": area, "pixel_id": sub.pixel_id[idx], "kind": kind, "origin_date": sub.dates[t0],
                    "h": int(h), "target_date": t_dates[j], "d_last_mm": d_last[idx],
                    "pred_change_mm": pred[idx, j], "base_change_mm": base[idx, j], "obs_change_mm": obs[idx],
                    "lo_change_mm": pred[idx, j] - band_j, "hi_change_mm": pred[idx, j] + band_j}))
    pixels = pd.concat(pix_rows, ignore_index=True)
    preds = pd.concat(pred_rows, ignore_index=True)
    pixels.to_parquet(out / "pixels.parquet", index=False)
    preds.to_parquet(out / "predictions.parquet", index=False)
    areas = load_yaml(CONFIGS / "areas.yaml")
    source = "synthetic" if synthetic else data_source(paths)
    meta = {
        "synthetic": synthetic,
        "data_notice": "SYNTHETIC DATA: generated for pipeline testing, not real ground motion." if synthetic else None,
        "disclaimer": DISCLAIMER, "attribution": ATTRIBUTION[source], "source": source,
        "los_note": LOS_NOTE[source] + ("" if synthetic else highpass_note(paths)),
        "areas": {k: {"name": v["name"], "bbox": v["bbox"]} for k, v in areas["areas"].items()},
        "horizons": hs.tolist(), "step_days": cfg["step_days"], "window": cfg["window"],
        "dates": {a: [str(d) for d in Cube.load(paths.processed / f"cube_{a}.npz").dates[[0, -1]]] for a in ("A", "B")},
        "model": {**model_info, "trained_on": "A", "scale_mm": scale,
                  "note": "Area B uses the model trained on A without fine-tuning."},
        "baseline": base_best, "band": {"quantile": BAND_Q, "mm_per_horizon": band,
                                        "source": "validation errors of this model, per area"},
        "backtest_label": "historical backtest",
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--out", type=Path, default=REPO / "app" / "backend" / "data")
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    seeds = a.seeds or (load_yaml(CONFIGS / "synthetic.yaml")["seeds"] if a.synthetic else load_yaml(CONFIGS / "train.yaml")["seeds"])
    meta = export(get_paths(a.synthetic), a.out, seeds, a.synthetic, a.device)
    print("exported to", a.out, "| model", meta["model"])


if __name__ == "__main__":
    main()
