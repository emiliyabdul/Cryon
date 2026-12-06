"""LiCSAR interferograms -> RawArea time series for areas A and B (small-baseline inversion).

    python -m cryon.licsar                  # reads configs/licsar.yaml + configs/areas.yaml
    python -m cryon.licsar --areas A        # one area only

Input: GEOC/ written by jobs/licsar_download.py (one folder per pair with
<pair>.geo.unw.tif, unwrapped phase in rad, 0 = no data, and <pair>.geo.cc.tif,
coherence 0-255). Output: data/raw/<area>.npz, the same RawArea the pipeline
reads, plus data/raw/licsar_manifest.json.

Per area: clip to the bbox, mask samples with low coherence, multilook to about
500 m, convert phase to LOS mm (positive = towards the satellite, LiCSBAS sign),
remove each interferogram's area median (spatial reference), optionally remove a
per-interferogram plane (`remove_ramp`) and a phase-vs-height term (`tropo_height`,
stratified troposphere) fitted on that interferogram alone, then solve each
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

from .config import CONFIGS, REPO, get_paths, load_yaml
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


def _design(lon: np.ndarray, lat: np.ndarray, hgt: np.ndarray | None, cfg: dict) -> np.ndarray | None:
    """Columns fitted per interferogram: offset, plus a plane (ramp) and/or height (stratified troposphere)."""
    cols = []
    if cfg.get("remove_ramp"):
        cols += [lon - lon.mean(), lat - lat.mean()]
    if cfg.get("tropo_height") and hgt is not None:
        h = np.where(np.isfinite(hgt), hgt, np.nanmedian(hgt))
        cols.append((h - h.mean()) / 1000.0)  # km
    if not cols:
        return None
    return np.column_stack([np.ones_like(lon)] + cols)


def remove_fit(v: np.ndarray, G: np.ndarray, min_cells: int = 50) -> np.ndarray:
    """Subtract the least-squares fit of v on G (NaN = invalid), refit once without 3-MAD outliers.

    Uses only this interferogram's own cells, so no information from other dates enters.
    Outliers are dropped from the fit so local deformation does not drive the ramp/height terms.
    """
    ok = np.isfinite(v)
    if ok.sum() < max(min_cells, 3 * G.shape[1]):
        return v
    for _ in range(2):
        coef, *_ = np.linalg.lstsq(G[ok], v[ok], rcond=None)
        res = v - G @ coef
        mad = np.nanmedian(np.abs(res[ok] - np.nanmedian(res[ok]))) * 1.4826
        keep = ok & (np.abs(res) <= 3 * mad) if mad > 0 else ok
        if keep.sum() < max(min_cells, 3 * G.shape[1]):
            break
        ok = keep
    return v - G @ coef


def loop_closure(obs: np.ndarray, pairs: list[str], cell_thr: float, ifg_thr: float,
                 min_cells: int = 50) -> dict:
    """Find unwrapping errors from triplets of interferograms (i-j, j-k, i-k).

    For a triplet the phases must close: ij + jk - ik = 0 up to noise. The closure is
    taken after removing its median (each interferogram has its own reference).
    An interferogram is bad if every loop it is part of has a closure RMS above
    `ifg_thr` mm. A cell of an interferogram is masked if every loop that sees the
    cell closes worse than `cell_thr` mm there. Interferograms or cells in no loop
    are kept. Each test uses only the interferograms themselves (no target data).
    """
    idx = {p: k for k, p in enumerate(pairs)}
    later: dict[str, list[str]] = {}
    for p in pairs:
        later.setdefault(p[:8], []).append(p[9:])
    loops = [(idx[f"{a}_{b}"], idx[f"{b}_{p[9:]}"], k)
             for k, p in enumerate(pairs) for a in [p[:8]] for b in later.get(a, [])
             if b < p[9:] and f"{b}_{p[9:]}" in idx]
    n_ifg, n_cell = obs.shape
    nloop = np.zeros((n_ifg, n_cell), np.int16)
    ngood = np.zeros((n_ifg, n_cell), np.int16)
    best = np.full(n_ifg, np.inf)
    rms_all = []
    for i, j, k in loops:
        c = obs[i].astype(np.float64) + obs[j] - obs[k]
        fin = np.isfinite(c)
        if fin.sum() < min_cells:
            continue
        c -= np.median(c[fin])
        good = fin & (np.abs(c) <= cell_thr)
        rms = float(np.sqrt(np.mean(c[fin] ** 2)))
        rms_all.append(rms)
        for m in (i, j, k):
            nloop[m] += fin
            ngood[m] += good
            best[m] = min(best[m], rms)
    in_loop = np.isfinite(best)
    return {"bad_ifg": in_loop & (best > ifg_thr), "cell_mask": (nloop > 0) & (ngood == 0),
            "n_loops": len(rms_all), "ifg_in_loops": int(in_loop.sum()),
            "median_loop_rms_mm": float(np.median(rms_all)) if rms_all else float("nan")}


def _read_cells(path: Path, bounds, shape: tuple[int, int], ml: int) -> np.ndarray | None:
    """A raster resampled onto the area window (bilinear), then averaged to cells; 0 = no data."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.windows import from_bounds

    if not path.exists():
        return None
    with rasterio.open(path) as r:
        a = r.read(1, window=from_bounds(*bounds, transform=r.transform), out_shape=shape, boundless=True,
                   fill_value=np.nan, resampling=Resampling.bilinear).astype(np.float64)
    a[(a == 0) | ~np.isfinite(a)] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(_blocks(a, ml), axis=(1, 3)).ravel()


def _median_std(rows) -> float:
    s = [np.nanstd(v) for v in rows if np.isfinite(v).sum() > 1]
    return float(np.median(s)) if s else float("nan")


def read_area(geoc: Path, frame: str, pairs: list[str], bbox, cfg: dict) -> dict:
    """Multilooked LOS mm per interferogram over bbox: obs (n_ifg, n_cell), NaN = invalid.

    Steps, each switched in the config: coherence mask -> loop-closure check
    (`loop_closure`) -> GACOS per-epoch troposphere (`gacos`) -> per-interferogram
    ramp/height fit. `noise` holds the median per-interferogram spatial std after each step.
    """
    import rasterio
    from rasterio.windows import Window, bounds as win_bounds, from_bounds

    ml = int(cfg["multilook"])
    first = geoc / pairs[0] / f"{pairs[0]}.geo.unw.tif"
    with rasterio.open(first) as r:
        win = from_bounds(*bbox, transform=r.transform).round_offsets().round_lengths()
        win = win.intersection(Window(0, 0, r.width, r.height))
        win = Window(win.col_off, win.row_off, win.width // ml * ml, win.height // ml * ml)
        if win.width < ml or win.height < ml:
            raise ValueError(f"bbox {bbox} does not overlap frame {frame}")
        tr = r.window_transform(win)
        bnds = win_bounds(win, r.transform)
    ny, nx = int(win.height) // ml, int(win.width) // ml
    cols, rows = np.meshgrid(np.arange(nx), np.arange(ny))
    lon = tr.c + (cols.ravel() + 0.5) * ml * tr.a
    lat = tr.f + (rows.ravel() + 0.5) * ml * tr.e

    hgt = None
    hfile = geoc / f"{frame}.geo.hgt.tif"
    if cfg.get("tropo_height") and hfile.exists():
        with rasterio.open(hfile) as r:
            h = r.read(1, window=win, boundless=True, fill_value=np.nan).astype(np.float64)
        h[(h == 0) | ~np.isfinite(h)] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            hgt = np.nanmean(_blocks(h, ml), axis=(1, 3)).ravel()
    elif cfg.get("tropo_height"):
        print(f"warning: {hfile.name} missing, height correction skipped", flush=True)
    G = _design(lon, lat, hgt, cfg)

    need = cfg["min_valid_frac"] * ml * ml
    to_mm = -cfg["wavelength_m"] / (4 * np.pi) * 1000.0
    weighted = bool(cfg.get("weighted_inversion"))
    obs = np.full((len(pairs), ny * nx), np.nan, np.float32)
    wts = np.full((len(pairs), ny * nx), np.nan, np.float32) if weighted else None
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
        if weighted:
            # inverse phase variance of a multilooked cell: L * g^2 / (1 - g^2) (Cramer-Rao)
            g = np.clip(_blocks(np.where(ok, cc, 0.0), ml).sum(axis=(1, 3)) / np.maximum(n, 1), 0.05, 0.95)
            wts[k] = np.where(n >= need, n * g ** 2 / (1 - g ** 2), np.nan).ravel()
        coh += _blocks(cc, ml).mean(axis=(1, 3)).ravel()
        if (k + 1) % 100 == 0:
            print(f"  read {k + 1}/{len(pairs)}", flush=True)
    noise = {"coherence_mask": _median_std(obs)}
    info: dict = {}

    if cfg.get("loop_closure"):
        rad = cfg["wavelength_m"] / (4 * np.pi) * 1000.0  # mm per radian
        lc = loop_closure(obs, pairs, cfg["loop_cell_rad"] * rad, cfg["loop_ifg_rad"] * rad)
        obs[lc["bad_ifg"]] = np.nan
        frac = float(lc["cell_mask"][~lc["bad_ifg"]].mean()) if (~lc["bad_ifg"]).any() else 0.0
        obs[lc["cell_mask"]] = np.nan
        for k in np.flatnonzero(np.isfinite(obs).any(axis=1)):
            obs[k] -= np.nanmedian(obs[k])
        info["loop_closure"] = {"n_loops": lc["n_loops"], "ifg_in_loops": lc["ifg_in_loops"],
                                "bad_ifg": int(lc["bad_ifg"].sum()), "cells_masked_frac": frac,
                                "median_loop_rms_mm": lc["median_loop_rms_mm"]}
        noise["loop_closure"] = _median_std(obs)
        print(f"  loop closure: {lc['n_loops']} loops, {lc['ifg_in_loops']}/{len(pairs)} ifgs in loops, "
              f"{int(lc['bad_ifg'].sum())} ifgs dropped, {frac:.1%} cells masked, "
              f"median loop RMS {lc['median_loop_rms_mm']:.1f} mm", flush=True)

    if cfg.get("gacos"):
        gdir = Path(cfg["gacos_dir"]) if cfg.get("gacos_dir") else geoc.parent / "GACOS"
        days = sorted({p[:8] for p in pairs} | {p[9:] for p in pairs})
        gac = {d: _read_cells(gdir / f"{d}.sltd.geo.tif", bnds, (int(win.height), int(win.width)), ml) for d in days}
        have = {d for d, g in gac.items() if g is not None}
        cor = obs.copy()
        done = []
        for k, p in enumerate(pairs):
            if p[:8] in have and p[9:] in have and np.isfinite(obs[k]).any():
                # LiCSAR sltd is the slant delay in radians, like unw (LiCSBAS03: unw - (sltd2 - sltd1))
                cor[k] = obs[k] - (gac[p[9:]] - gac[p[:8]]) * to_mm
                cor[k] -= np.nanmedian(cor[k])
                done.append(k)
        before, after = _median_std(obs[done]), _median_std(cor[done])
        use = cfg["gacos"] is True or (bool(done) and after < before)  # "auto": keep only if it lowers the noise
        print(f"  GACOS: {len(have)}/{len(days)} epochs, {len(done)}/{len(pairs)} ifgs corrected, "
              f"median std {before:.1f} -> {after:.1f} mm on those -> {'used' if use else 'NOT used'}", flush=True)
        info["gacos"] = {"epochs": len(have), "of_epochs": len(days), "ifgs_corrected": len(done),
                         "std_before_mm": before, "std_after_mm": after, "used": bool(use)}
        if use:
            obs = cor
        noise["gacos"] = _median_std(obs)
        del cor

    if G is not None:
        for k in range(len(pairs)):
            if np.isfinite(obs[k]).any():
                obs[k] = remove_fit(obs[k].astype(np.float64), G)
                obs[k] -= np.nanmedian(obs[k])
        noise["ramp_height"] = _median_std(obs)
    print("  noise (median spatial std per interferogram, mm): "
          + ", ".join(f"{k} {v:.1f}" for k, v in noise.items()), flush=True)

    land = np.ones(ny * nx)
    mask = geoc / f"{frame}.geo.landmask.tif"
    if mask.exists():
        with rasterio.open(mask) as r:
            lm = np.nan_to_num(r.read(1, window=win), nan=0.0)
        land = _blocks(lm, ml).mean(axis=(1, 3)).ravel()
    if weighted:
        wts[~np.isfinite(obs)] = np.nan
        wts /= np.nanmedian(wts)  # median weight 1, so nsbas_gamma keeps its meaning
    return {"obs": obs, "weights": wts, "lon": lon, "lat": lat, "coherence": coh / len(pairs), "land": land,
            "noise": noise, "info": info}


def invert(obs: np.ndarray, pairs: list[str], epochs: np.ndarray, gamma: float, chunk: int = 1000,
           weights: np.ndarray | None = None) -> np.ndarray:
    """Displacement (n_cell, n_epoch) mm relative to the first epoch; NaN where unobserved.

    Unknowns per pixel: d_1..d_{E-1} (d_0 = 0), velocity v and offset c.
    Rows: every valid interferogram d_j - d_i = obs, plus gamma * (d_k - v t_k - c) = 0.
    weights (same shape as obs, optional): per-observation weights (weighted least squares).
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
        if weights is None:
            wt = w.astype(np.float64)
        else:
            wt = weights[:, a:a + chunk].T.astype(np.float64)
            wt = np.where(w & np.isfinite(wt), wt, 0.0)
        p = o.shape[0]
        N = np.broadcast_to(con, (p, n, n)).copy()
        b = np.zeros((p, n))
        for m in range(len(pairs)):
            i, j = ei[m] - 1, ej[m] - 1  # unknown index, -1 = d_0 (fixed)
            wm, om = wt[:, m], wt[:, m] * o[:, m]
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


def spatial_highpass(disp: np.ndarray, lon: np.ndarray, lat: np.ndarray, radius_km: float,
                     min_pixels: int = 50) -> np.ndarray:
    """Subtract, on each date, the mean of the other pixels within radius_km (NaN-aware).

    Removes the long-wavelength part of each date (turbulent troposphere, ~30-40 km range
    here) and keeps local motion (bowls of 1-3 km). Each date uses only its own values, so
    no information moves between dates. Motion wider than ~radius_km is removed too: the
    result is displacement relative to the surroundings. NaN where fewer than min_pixels
    neighbours are valid.
    """
    from scipy.sparse import csr_matrix
    from scipy.spatial import cKDTree

    lat0 = np.deg2rad(np.mean(lat))
    xy = np.column_stack([(lon - lon.mean()) * 111.32 * np.cos(lat0), (lat - lat.mean()) * 110.57])
    pairs = cKDTree(xy).query_pairs(radius_km, output_type="ndarray")
    i = np.concatenate([pairs[:, 0], pairs[:, 1]])
    j = np.concatenate([pairs[:, 1], pairs[:, 0]])
    del pairs
    A = csr_matrix((np.ones(len(i), np.float32), (i, j)), shape=(len(xy), len(xy)))
    ok = np.isfinite(disp)
    s = A @ np.where(ok, disp, 0.0).astype(np.float32)
    n = A @ ok.astype(np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n >= min_pixels, disp - s / n, np.nan).astype(np.float32)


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
    wts = r["weights"][:, keep] if r["weights"] is not None else None
    disp = invert(r["obs"][:, keep], pairs, epochs, cfg["nsbas_gamma"], cfg["chunk"], wts)
    extra = {}
    if cfg.get("highpass_km"):
        before = float(np.nanmedian(np.nanstd(disp, axis=0)))
        disp = spatial_highpass(disp, r["lon"][keep], r["lat"][keep], cfg["highpass_km"],
                                cfg.get("highpass_min_pixels", 50))
        after = float(np.nanmedian(np.nanstd(disp, axis=0)))
        extra["highpass"] = {"radius_km": cfg["highpass_km"], "median_spatial_std_per_date_mm": [before, after]}
        print(f"{name}: spatial high-pass {cfg['highpass_km']} km: median spatial std per date "
              f"{before:.1f} -> {after:.1f} mm", flush=True)
    raw = RawArea(
        name=name, dates=epochs, disp=disp,
        lon=r["lon"][keep], lat=r["lat"][keep],
        quality=r["coherence"][keep].astype(np.float32),
        water=r["land"][keep] < cfg["min_land_frac"],
    )
    return raw, {"noise_steps_mm": r["noise"], **r["info"], **extra}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(CONFIGS / "licsar.yaml"))
    ap.add_argument("--areas", nargs="+", default=["A", "B"])
    ap.add_argument("--out", default=None, help="default: data/raw of the run (runs/<CRYON_RUN>/data/raw if set)")
    a = ap.parse_args()
    cfg = load_yaml(a.config)
    areas = load_yaml(CONFIGS / "areas.yaml")["areas"]
    geoc = Path(cfg["frame_dir"])
    geoc = (geoc if geoc.is_absolute() else REPO / geoc) / "GEOC"
    pairs = list_pairs(geoc, cfg["start"], cfg["end"])
    if len(pairs) < 10:
        raise SystemExit(f"only {len(pairs)} complete pairs in {geoc}; run jobs/licsar_download.py first")
    out = Path(a.out) if a.out else get_paths().ensure().raw
    summary = {"source": "COMET-LiCSAR", "frame": cfg["frame"], "n_pairs": len(pairs),
               "first_pair": pairs[0], "last_pair": pairs[-1], "settings": cfg, "areas": {}}
    for name in a.areas:
        raw, steps = build_area(name, geoc, cfg["frame"], pairs, areas[name]["bbox"], cfg)
        raw.save(out / f"{name}.npz")
        ok = np.isfinite(raw.disp)
        summary["areas"][name] = {"pixels": int(raw.disp.shape[0]), "epochs": int(raw.disp.shape[1]),
                                  "observed_frac": float(ok.mean()), "water_pixels": int(raw.water.sum()),
                                  **steps}
        print(f"{name}: saved {out / f'{name}.npz'} {summary['areas'][name]}", flush=True)
    (out / "licsar_manifest.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
