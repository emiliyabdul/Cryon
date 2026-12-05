"""LiCSAR interferograms -> RawArea time series for areas A and B (small-baseline inversion).

    python -m cryon.licsar                  # reads configs/licsar.yaml + configs/areas.yaml
    python -m cryon.licsar --areas A        # one area only

Input: GEOC/ written by jobs/licsar_download.py (one folder per pair with
<pair>.geo.unw.tif, unwrapped phase in rad, 0 = no data, and <pair>.geo.cc.tif,
coherence 0-255). Output: data/raw/<area>.npz, the same RawArea the pipeline
reads, plus data/raw/licsar_manifest.json.

Per area: clip to the bbox, mask samples with low coherence, multilook to about
500 m, convert phase to LOS mm (positive = towards the satellite, LiCSBAS sign),
remove each interferogram's area median (spatial reference), then solve each
pixel's displacement at every epoch by least squares over all its valid
interferograms. A weak linear-trend constraint (NSBAS, weight `nsbas_gamma`)
bridges gaps in the network; epochs that no valid interferogram touches are NaN.
"""
from __future__ import annotations

import argparse
import json
import re
import warnings
from pathlib import Path

import numpy as np

from .config import CONFIGS, REPO, load_yaml
from .io import RawArea

PAIR = re.compile(r"^(\d{8})_(\d{8})$")


TIFF_MAGIC = (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+")


def is_tiff(path: Path) -> bool:
    """True if path exists and starts with a TIFF/BigTIFF header (servers can return HTML pages)."""
    try:
        with open(path, "rb") as fh:
            return fh.read(4) in TIFF_MAGIC
    except OSError:
        return False


def list_pairs(geoc: Path, start: str, end: str) -> list[str]:
    """Pairs inside [start, end] whose unw and cc files are both present and are GeoTIFFs."""
    out, bad = [], []
    for d in sorted(geoc.iterdir()):
        m = PAIR.match(d.name)
        if not m or m.group(1) < start or m.group(2) > end:
            continue
        files = [d / f"{d.name}.geo.{ext}.tif" for ext in ("unw", "cc")]
        if not all(f.exists() for f in files):
            continue
        (out if all(is_tiff(f) for f in files) else bad).append(d.name)
    if bad:
        print(f"skipping {len(bad)} pairs whose files are not GeoTIFFs (e.g. {bad[0]}); "
              "rerun jobs/licsar_download.py to replace them", flush=True)
    return out


def epochs_of(pairs: list[str]) -> np.ndarray:
    days = sorted({p[:8] for p in pairs} | {p[9:] for p in pairs})
    return np.array([f"{d[:4]}-{d[4:6]}-{d[6:]}" for d in days], dtype="datetime64[D]")


def _blocks(a: np.ndarray, ml: int) -> np.ndarray:
    h, w = a.shape
    return a.reshape(h // ml, ml, w // ml, ml)


def read_area(geoc: Path, frame: str, pairs: list[str], bbox, cfg: dict) -> dict:
    """Multilooked LOS mm per interferogram over bbox: obs (n_ifg, n_cell), NaN = invalid."""
    import rasterio
    from rasterio.windows import Window, from_bounds

    ml = int(cfg["multilook"])
    first = geoc / pairs[0] / f"{pairs[0]}.geo.unw.tif"
    with rasterio.open(first) as r:
        win = from_bounds(*bbox, transform=r.transform).round_offsets().round_lengths()
        win = win.intersection(Window(0, 0, r.width, r.height))
        win = Window(win.col_off, win.row_off, win.width // ml * ml, win.height // ml * ml)
        if win.width < ml or win.height < ml:
            raise ValueError(f"bbox {bbox} does not overlap frame {frame}")
        tr = r.window_transform(win)
    ny, nx = int(win.height) // ml, int(win.width) // ml
    cols, rows = np.meshgrid(np.arange(nx), np.arange(ny))
    lon = tr.c + (cols.ravel() + 0.5) * ml * tr.a
    lat = tr.f + (rows.ravel() + 0.5) * ml * tr.e

    need = cfg["min_valid_frac"] * ml * ml
    to_mm = -cfg["wavelength_m"] / (4 * np.pi) * 1000.0
    obs = np.full((len(pairs), ny * nx), np.nan, np.float32)
    coh = np.zeros(ny * nx, np.float64)
    for k, p in enumerate(pairs):
        with rasterio.open(geoc / p / f"{p}.geo.unw.tif") as r:
            unw = r.read(1, window=win)
        with rasterio.open(geoc / p / f"{p}.geo.cc.tif") as r:
            cc = r.read(1, window=win).astype(np.float32) / 255.0
        ok = np.isfinite(unw) & (unw != 0) & (cc >= cfg["min_coherence"])
        n = _blocks(ok, ml).sum(axis=(1, 3))
        s = _blocks(np.where(ok, unw, 0.0), ml).sum(axis=(1, 3))
        v = np.where(n >= need, s / np.maximum(n, 1), np.nan).ravel() * to_mm
        if np.isfinite(v).any():
            v -= np.nanmedian(v)
        obs[k] = v
        coh += _blocks(cc, ml).mean(axis=(1, 3)).ravel()
        if (k + 1) % 100 == 0:
            print(f"  read {k + 1}/{len(pairs)}", flush=True)

    land = np.ones(ny * nx)
    mask = geoc / f"{frame}.geo.landmask.tif"
    if mask.exists():
        with rasterio.open(mask) as r:
            lm = np.nan_to_num(r.read(1, window=win), nan=0.0)
        land = _blocks(lm, ml).mean(axis=(1, 3)).ravel()
    return {"obs": obs, "lon": lon, "lat": lat, "coherence": coh / len(pairs), "land": land}


def invert(obs: np.ndarray, pairs: list[str], epochs: np.ndarray, gamma: float, chunk: int = 1000) -> np.ndarray:
    """Displacement (n_cell, n_epoch) mm relative to the first epoch; NaN where unobserved.

    Unknowns per pixel: d_1..d_{E-1} (d_0 = 0), velocity v and offset c.
    Rows: every valid interferogram d_j - d_i = obs, plus gamma * (d_k - v t_k - c) = 0.
    """
    E = len(epochs)
    idx = {str(e).replace("-", ""): i for i, e in enumerate(epochs)}
    ei = np.array([idx[p[:8]] for p in pairs])
    ej = np.array([idx[p[9:]] for p in pairs])
    t = ((epochs - epochs[0]) / np.timedelta64(1, "D")).astype(np.float64) / 365.25
    n = E + 1  # unknown k-1 for d_k (k >= 1), then v, c
    G = np.zeros((E, n))
    for k in range(E):
        if k:
            G[k, k - 1] = gamma
        G[k, E - 1], G[k, E] = -gamma * t[k], -gamma
    con = G.T @ G

    P = obs.shape[1]
    out = np.full((P, E), np.nan, np.float32)
    for a in range(0, P, chunk):
        o = obs[:, a:a + chunk].T.astype(np.float64)  # (p, m)
        w = np.isfinite(o)
        o = np.where(w, o, 0.0)
        p = o.shape[0]
        N = np.broadcast_to(con, (p, n, n)).copy()
        b = np.zeros((p, n))
        for m in range(len(pairs)):
            i, j = ei[m] - 1, ej[m] - 1  # unknown index, -1 = d_0 (fixed)
            wm, om = w[:, m], o[:, m]
            if j >= 0:
                N[:, j, j] += wm
                b[:, j] += om
            if i >= 0:
                N[:, i, i] += wm
                b[:, i] -= om
            if i >= 0 and j >= 0:
                N[:, i, j] -= wm
                N[:, j, i] -= wm
        x = np.linalg.solve(N, b[..., None])[..., 0]
        d = np.concatenate([np.zeros((p, 1)), x[:, :E - 1]], axis=1)
        seen = np.zeros((p, E), bool)
        for m in range(len(pairs)):
            seen[:, ei[m]] |= w[:, m]
            seen[:, ej[m]] |= w[:, m]
        out[a:a + p] = np.where(seen, d, np.nan)
    return out


def build_area(name: str, geoc: Path, frame: str, pairs: list[str], bbox, cfg: dict) -> RawArea:
    epochs = epochs_of(pairs)
    print(f"{name}: {len(pairs)} interferograms, {len(epochs)} epochs {epochs[0]}..{epochs[-1]}", flush=True)
    r = read_area(geoc, frame, pairs, bbox, cfg)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        frac = np.isfinite(r["obs"]).mean(axis=0)
    keep = frac >= cfg["min_ifg_frac"]
    print(f"{name}: {keep.sum()}/{keep.size} cells with valid data in >= {cfg['min_ifg_frac']:.0%} of interferograms",
          flush=True)
    disp = invert(r["obs"][:, keep], pairs, epochs, cfg["nsbas_gamma"], cfg["chunk"])
    return RawArea(
        name=name, dates=epochs, disp=disp,
        lon=r["lon"][keep], lat=r["lat"][keep],
        quality=r["coherence"][keep].astype(np.float32),
        water=r["land"][keep] < cfg["min_land_frac"],
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(CONFIGS / "licsar.yaml"))
    ap.add_argument("--areas", nargs="+", default=["A", "B"])
    ap.add_argument("--out", default=str(REPO / "data" / "raw"))
    a = ap.parse_args()
    cfg = load_yaml(a.config)
    areas = load_yaml(CONFIGS / "areas.yaml")["areas"]
    geoc = Path(cfg["frame_dir"])
    geoc = (geoc if geoc.is_absolute() else REPO / geoc) / "GEOC"
    pairs = list_pairs(geoc, cfg["start"], cfg["end"])
    if len(pairs) < 10:
        raise SystemExit(f"only {len(pairs)} complete pairs in {geoc}; run jobs/licsar_download.py first")
    out = Path(a.out)
    summary = {"source": "COMET-LiCSAR", "frame": cfg["frame"], "n_pairs": len(pairs),
               "first_pair": pairs[0], "last_pair": pairs[-1], "settings": cfg, "areas": {}}
    for name in a.areas:
        raw = build_area(name, geoc, cfg["frame"], pairs, areas[name]["bbox"], cfg)
        raw.save(out / f"{name}.npz")
        ok = np.isfinite(raw.disp)
        summary["areas"][name] = {"pixels": int(raw.disp.shape[0]), "epochs": int(raw.disp.shape[1]),
                                  "observed_frac": float(ok.mean()), "water_pixels": int(raw.water.sum())}
        print(f"{name}: saved {out / f'{name}.npz'} {summary['areas'][name]}", flush=True)
    (out / "licsar_manifest.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
