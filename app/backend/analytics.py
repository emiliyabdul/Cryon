"""Hotspots and area statistics computed from the exported pixel data. No model runs here."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage

MIN_V = 5.0          # mm/yr: reliable pixels at least this fast can belong to a hotspot
LINK_KM = 1.6        # pixels closer than this (single linkage) join the same hotspot
MIN_PIXELS = 6


def km_xy(lon, lat, lon0, lat0):
    return (np.asarray(lon) - lon0) * 111.32 * np.cos(np.deg2rad(lat0)), (np.asarray(lat) - lat0) * 110.57


def point_in_polygon(lon, lat, poly) -> np.ndarray:
    """Even-odd rule; poly is [[lon, lat], ...]. Vectorised over points."""
    lon, lat = np.asarray(lon, float), np.asarray(lat, float)
    inside = np.zeros(lon.shape, bool)
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if yi != yj:
            cross = ((yi > lat) != (yj > lat)) & (lon < (xj - xi) * (lat - yi) / (yj - yi) + xi)
            inside ^= cross
        j = i
    return inside


def polygon_km2(poly) -> float:
    lat0 = float(np.mean([p[1] for p in poly]))
    kx, ky = 111.32 * np.cos(np.deg2rad(lat0)), 110.57
    s, j = 0.0, len(poly) - 1
    for i in range(len(poly)):
        s += poly[j][0] * kx * poly[i][1] * ky - poly[i][0] * kx * poly[j][1] * ky
        j = i
    return abs(s) / 2


def velocity_stats(v: np.ndarray, reliable: np.ndarray | None = None) -> dict:
    v = np.asarray(v, float)
    if not len(v):
        return {"n": 0, "rel": 0, "mean": 0.0, "p05": 0.0, "p25": 0.0, "p50": 0.0, "p75": 0.0, "p95": 0.0, "min": 0.0, "max": 0.0}
    q = np.quantile(v, [0.05, 0.25, 0.5, 0.75, 0.95])
    return {"n": int(len(v)), "rel": int(reliable.sum()) if reliable is not None else int(len(v)),
            "mean": float(v.mean()), "p05": float(q[0]), "p25": float(q[1]), "p50": float(q[2]),
            "p75": float(q[3]), "p95": float(q[4]), "min": float(v.min()), "max": float(v.max())}


def nearest_place(lon: float, lat: float, places: list[dict]) -> str:
    best, bd = None, 1e9
    for p in places:
        if p.get("kind") == "water":
            continue
        d = np.hypot((p["lon"] - lon) * np.cos(np.deg2rad(lat)), p["lat"] - lat)
        if d < bd:
            best, bd = p["name"], d
    return best or "unnamed"


def find_hotspots(pixels: pd.DataFrame, places: list[dict]) -> list[dict]:
    """Single-linkage clusters of reliable pixels with |v| >= MIN_V and the same sign.

    `pixels` needs pixel_id, lon, lat, velocity_mm_yr, reliable. Named after the nearest place.
    """
    out = []
    df = pixels[pixels.reliable & (pixels.velocity_mm_yr.abs() >= MIN_V)]
    lon0, lat0 = float(pixels.lon.min()), float(pixels.lat.min())
    for sign, kind in ((-1, "Subsiding"), (1, "Uplift")):
        d = df[np.sign(df.velocity_mm_yr) == sign]
        if len(d) < MIN_PIXELS:
            continue
        x, y = km_xy(d.lon.to_numpy(), d.lat.to_numpy(), lon0, lat0)
        labels = fcluster(linkage(np.column_stack([x, y]), "single"), LINK_KM, "distance")
        for lab in np.unique(labels):
            m = labels == lab
            if m.sum() < MIN_PIXELS:
                continue
            g = d[m]
            cx, cy = float(g.lon.mean()), float(g.lat.mean())
            rad = float(np.hypot(*km_xy(g.lon.to_numpy(), g.lat.to_numpy(), cx, cy)).max()) + 0.5
            out.append({"kind": kind, "lon": cx, "lat": cy, "radKm": rad,
                        "name": nearest_place(cx, cy, places),
                        "pixel_ids": g.sort_values("velocity_mm_yr", key=lambda s: -s.abs()).pixel_id.astype(int).tolist(),
                        "stats": velocity_stats(g.velocity_mm_yr.to_numpy(), g.reliable.to_numpy())})
    out.sort(key=lambda h: -abs(h["stats"]["mean"]))
    seen: dict[str, int] = {}
    for i, h in enumerate(out):
        h["id"] = f"H-{i + 1:02d}"
        h["key"] = i
        seen[h["name"]] = seen.get(h["name"], 0) + 1
        if seen[h["name"]] > 1:
            h["name"] = f"{h['name']} ({seen[h['name']]})"
    return out
