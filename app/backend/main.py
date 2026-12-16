"""Cryon demo API. Reads the files written by `python -m cryon.predict`; no model runs here.

    uvicorn app.backend.main:app --port 8000
"""
from __future__ import annotations

import io
import json
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import Response
from pydantic import BaseModel

from . import analytics as an
from fastapi.staticfiles import StaticFiles

HERE = Path(__file__).resolve().parent


def _clean(a) -> list:
    """NaN -> None so the JSON is valid."""
    return [None if (v is None or (isinstance(v, float) and np.isnan(v))) else v for v in np.asarray(a, dtype=object).tolist()]


def _round(a, n=2) -> list:
    return _clean(np.round(np.asarray(a, dtype=float), n))


class AreaQuery(BaseModel):
    area: str = "A"
    polygon: list[list[float]]


class Store:
    def __init__(self, data_dir: Path):
        self.meta = json.loads((data_dir / "meta.json").read_text())
        self.pixels = pd.read_parquet(data_dir / "pixels.parquet")
        self.preds = pd.read_parquet(data_dir / "predictions.parquet")
        self.series = {}
        for area in self.meta["areas"]:
            with np.load(data_dir / f"series_{area}.npz") as z:
                self.series[area] = {"dates": z["dates"], "disp": z["disp"], "filled": z["filled"],
                                     "row": {int(p): i for i, p in enumerate(z["pixel_id"])}}
        self.places = json.loads((HERE / "places.json").read_text())
        self.order, self.first, self.cum = {}, {}, {}
        for area, s in self.series.items():
            disp = s["disp"].astype(np.float32)
            first = np.array([row[~np.isnan(row)][0] if (~np.isnan(row)).any() else 0.0 for row in disp], np.float32)
            self.first[area] = first
            self.cum[area] = disp - first[:, None]
            self.order[area] = np.array(sorted(s["row"], key=s["row"].get), dtype=np.int64)
        self.pixels = self.pixels.set_index(["area", "pixel_id"], drop=False).sort_index()
        self.preds = self.preds.set_index(["area", "pixel_id"]).sort_index()
        self.hotspots = {a: an.find_hotspots(self.pixels.loc[a], self.places[a]["places"]) for a in self.series}
        self.meta["epochs"] = {a: {"start": str(s["dates"][0]), "end": str(s["dates"][-1]), "n": int(len(s["dates"]))}
                               for a, s in self.series.items()}
        self.meta["places"] = self.places

    def area_pixels(self, area: str) -> pd.DataFrame:
        """Pixels of one area in the same order as the series and cumulative matrix rows."""
        return self.pixels.loc[area].loc[self.order[area]]


def create_app(data_dir: Path | None = None) -> FastAPI:
    data_dir = Path(data_dir or os.environ.get("CRYON_DATA", HERE / "data"))
    store = Store(data_dir)
    app = FastAPI(title="Cryon", description="Ground deformation screening demo")
    app.add_middleware(GZipMiddleware, minimum_size=1000)

    def pixel_or_404(area: str, pixel_id: int) -> pd.Series:
        try:
            return store.pixels.loc[(area, pixel_id)]
        except KeyError:
            raise HTTPException(404, f"no pixel {area}/{pixel_id}")

    @app.get("/api/meta")
    def meta():
        return store.meta

    @app.get("/api/pixels")
    def pixels(area: str = "A"):
        if area not in store.meta["areas"]:
            raise HTTPException(404, f"unknown area {area}")
        df = store.area_pixels(area)
        return {"id": df.pixel_id.astype(int).tolist(), "lon": df.lon.round(5).tolist(), "lat": df.lat.round(5).tolist(),
                "v": df.velocity_mm_yr.round(2).tolist(), "quality": df.quality_flag.tolist(),
                "reliable": df.reliable.astype(int).tolist(), "split": df["split"].tolist()}

    @app.get("/api/cumulative/{area}")
    def cumulative(area: str):
        """Displacement since the first epoch, int16 tenths of mm, rows = /api/pixels order, -32768 = missing."""
        if area not in store.cum:
            raise HTTPException(404, f"unknown area {area}")
        c = store.cum[area]
        arr = np.where(np.isnan(c), -32768, np.clip(np.round(c * 10), -32767, 32767)).astype("<i2")
        return Response(arr.tobytes(), media_type="application/octet-stream",
                        headers={"X-Rows": str(arr.shape[0]), "X-Cols": str(arr.shape[1]),
                                 "Access-Control-Expose-Headers": "X-Rows, X-Cols"})

    def forecast_block(area: str, pixel_id: int, kind: str, off: float = 0.0):
        try:
            df = store.preds.loc[(area, pixel_id)]
        except KeyError:
            return None
        df = df[df.kind == kind].sort_values("h")
        if df.empty:
            return None
        base = df.d_last_mm.to_numpy() - off
        return {"origin_date": str(df.origin_date.iloc[0].date()), "dates": [str(d.date()) for d in df.target_date],
                "horizons": df.h.tolist(), "last_value_mm": round(float(base[0]), 2),
                "model_mm": _round(base + df.pred_change_mm), "baseline_mm": _round(base + df.base_change_mm),
                "lo_mm": _round(base + df.lo_change_mm), "hi_mm": _round(base + df.hi_change_mm),
                "observed_mm": _round(base + df.obs_change_mm)}

    @app.get("/api/pixel/{area}/{pixel_id}")
    def pixel(area: str, pixel_id: int):
        info = pixel_or_404(area, pixel_id)
        s = store.series[area]
        r = s["row"][pixel_id]
        off = float(store.first[area][r])
        return {
            "area": area, "pixel_id": pixel_id, "lon": float(info.lon), "lat": float(info.lat),
            "velocity_mm_yr": round(float(info.velocity_mm_yr), 2), "quality_flag": info.quality_flag,
            "quality": round(float(info.quality), 3), "reliable": bool(info.reliable), "split": info.split,
            "history": {"dates": [str(d) for d in s["dates"]], "disp_mm": _round(store.cum[area][r]),
                        "filled": s["filled"][r].astype(bool).tolist()},
            "backtest": forecast_block(area, pixel_id, "backtest", off),
            "forecast": forecast_block(area, pixel_id, "forecast", off),
        }

    @app.get("/api/forecast/{area}")
    def forecast_map(area: str, kind: str = "forecast"):
        """Every pixel's predicted change (mm, from its last value) at each horizon, rows = /api/pixels order.

        null where a pixel has no forecast (too many missing steps in its input window)."""
        if area not in store.series:
            raise HTTPException(404, f"unknown area {area}")
        if kind not in ("forecast", "backtest"):
            raise HTTPException(422, "kind must be forecast or backtest")
        p = store.preds.loc[area]
        p = p[p.kind == kind]
        if p.empty:
            return {"kind": kind, "origin_date": None, "horizons": [], "dates": [], "model": [], "lo": [], "hi": [], "baseline": [], "observed": []}
        order = store.order[area]
        hs = sorted(int(h) for h in p.h.unique())
        out = {"kind": kind, "origin_date": str(p.origin_date.iloc[0].date()), "horizons": hs, "dates": [],
               "model": [], "lo": [], "hi": [], "baseline": [], "observed": []}
        for h in hs:
            g = p[p.h == h]
            out["dates"].append(str(g.target_date.iloc[0].date()))
            g = g.reindex(order)
            for key, col in (("model", "pred_change_mm"), ("lo", "lo_change_mm"), ("hi", "hi_change_mm"),
                             ("baseline", "base_change_mm"), ("observed", "obs_change_mm")):
                out[key].append(_round(g[col], 1))
        return out

    def group_summary(area: str, ids: list[int]) -> dict | None:
        """Mean cumulative series (with middle 50 %) and the mean of the members' model forecasts."""
        s = store.series[area]
        rows = [s["row"][i] for i in ids if i in s["row"]]
        if not rows:
            return None
        c = store.cum[area][rows]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-missing epochs give NaN, sent as null
            mean, lo, hi = np.nanmean(c, 0), np.nanpercentile(c, 25, 0), np.nanpercentile(c, 75, 0)
        out = {"dates": [str(d) for d in s["dates"]], "mean_mm": _round(mean), "lo_mm": _round(lo), "hi_mm": _round(hi),
               "forecast": None}
        fc = store.preds[store.preds.kind == "forecast"]
        idx = [(area, i) for i in ids if (area, i) in fc.index]
        if idx:
            f = fc.loc[idx].copy()
            f["off"] = [store.first[area][s["row"][i]] for _, i in f.index]
            g = f.assign(last=f.d_last_mm - f.off).groupby("h")
            last = float((f.d_last_mm - f.off).groupby(level=[0, 1]).first().mean())
            base = g["last"].mean()
            out["forecast"] = {
                "origin_date": str(f.origin_date.iloc[0].date()), "last_value_mm": round(last, 2),
                "dates": [str(d.date()) for d in g.target_date.first()], "horizons": [int(h) for h in base.index],
                "model_mm": _round(base + g.pred_change_mm.mean()), "baseline_mm": _round(base + g.base_change_mm.mean()),
                "lo_mm": _round(base + g.lo_change_mm.mean()), "hi_mm": _round(base + g.hi_change_mm.mean())}
        return out

    def hotspot_json(area: str, h: dict, detail: bool) -> dict:
        st = h["stats"]
        out = {"key": h["key"], "id": h["id"], "name": h["name"], "kind": h["kind"], "lon": h["lon"], "lat": h["lat"],
               "radKm": round(h["radKm"], 2), "km2": round(float(np.pi * h["radKm"] ** 2 * min(1, st["n"] / 260 + 0.25)), 1),
               "stats": {k: round(v, 2) if isinstance(v, float) else v for k, v in st.items()}}
        if detail:
            df = store.pixels.loc[area]
            out["members"] = [{"id": i, "v": round(float(df.loc[i].velocity_mm_yr), 2), "quality": df.loc[i].quality_flag}
                              for i in h["pixel_ids"][:8]]
        out["series"] = group_summary(area, h["pixel_ids"] if detail else h["pixel_ids"][:60])
        return out

    @app.get("/api/hotspots")
    def hotspots(area: str = "A"):
        if area not in store.hotspots:
            raise HTTPException(404, f"unknown area {area}")
        return [hotspot_json(area, h, detail=True) for h in store.hotspots[area]]

    @app.post("/api/area")
    def area_stats(q: AreaQuery):
        if q.area not in store.series:
            raise HTTPException(404, f"unknown area {q.area}")
        if len(q.polygon) < 3 or any(len(p) != 2 for p in q.polygon):
            raise HTTPException(422, "polygon needs at least 3 [lon, lat] points")
        df = store.area_pixels(q.area)
        inside = an.point_in_polygon(df.lon.to_numpy(), df.lat.to_numpy(), q.polygon)
        d = df[inside]
        rel = d[d.reliable]
        st = an.velocity_stats(rel.velocity_mm_yr.to_numpy() if len(rel) else d.velocity_mm_yr.to_numpy(), rel.reliable.to_numpy() if len(rel) else None)
        st.update(n=int(len(d)), rel=int(len(rel)))
        return {"area": q.area, "km2": round(an.polygon_km2(q.polygon), 1), "stats": st,
                "pixel_ids": d.pixel_id.astype(int).tolist(),
                "series": group_summary(q.area, (rel if len(rel) else d).pixel_id.astype(int).tolist())}

    def ranking_df(area: str, n: int, reliable_only: bool) -> pd.DataFrame:
        df = store.pixels.loc[area]
        if reliable_only:
            df = df[df.reliable]
        df = df.assign(abs_v=df.velocity_mm_yr.abs()).sort_values("abs_v", ascending=False).head(n)
        return df[["pixel_id", "lon", "lat", "velocity_mm_yr", "quality", "quality_flag", "split"]].round(4)

    @app.get("/api/ranking")
    def ranking(area: str = "A", n: int = Query(50, le=1000), reliable_only: bool = True):
        return ranking_df(area, n, reliable_only).to_dict("records")

    @app.get("/api/ranking.csv")
    def ranking_csv(area: str = "A", n: int = Query(50, le=1000), reliable_only: bool = True):
        buf = io.StringIO()
        for line in ("Cryon ranking of fastest-moving pixels along the satellite line of sight (mm/yr).",
                     store.meta["disclaimer"], store.meta["attribution"]) + (
                     (store.meta["data_notice"],) if store.meta.get("data_notice") else ()):
            buf.write(f"# {line}\n")
        ranking_df(area, n, reliable_only).to_csv(buf, index=False)
        return Response(buf.getvalue(), media_type="text/csv",
                        headers={"Content-Disposition": f'attachment; filename="cryon_ranking_{area}.csv"'})

    static = Path(os.environ.get("CRYON_STATIC", HERE.parent / "frontend" / "dist"))
    if static.is_dir():
        app.mount("/", StaticFiles(directory=static, html=True), name="static")
    return app


def _default_app() -> FastAPI:
    return create_app()


app = _default_app() if (Path(os.environ.get("CRYON_DATA", HERE / "data")) / "meta.json").exists() else None
