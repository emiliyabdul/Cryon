import numpy as np
import pandas as pd

from app.backend import analytics as an

SQ = [[0, 0], [2, 0], [2, 2], [0, 2]]


def test_point_in_polygon():
    assert an.point_in_polygon([1, 3, -1], [1, 1, 1], SQ).tolist() == [True, False, False]


def test_point_in_concave_polygon():
    c = [[0, 0], [4, 0], [4, 4], [2, 1], [0, 4]]       # notch from the top
    assert an.point_in_polygon([2, 0.3, 3.7], [3, 3, 3], c).tolist() == [False, True, True]


def test_polygon_area_km2():
    # 0.1 x 0.1 degree box at lat 40: about 8.5 km x 11.06 km
    a = an.polygon_km2([[0, 40], [0.1, 40], [0.1, 40.1], [0, 40.1]])
    assert abs(a - 8.53 * 11.057) < 1.5


def _px(n, lon, lat, v, start=0):
    return pd.DataFrame({"pixel_id": np.arange(start, start + n), "lon": lon + np.arange(n) * 0.002, "lat": lat,
                         "velocity_mm_yr": v, "reliable": True})


def test_hotspots_separate_clusters_and_signs():
    px = pd.concat([_px(10, 46.0, 40.5, -15.0), _px(10, 47.0, 40.9, +9.0, 100), _px(10, 46.5, 40.7, -2.0, 200)])
    places = [{"name": "Ganja", "lon": 46.0, "lat": 40.5, "kind": "city"}, {"name": "Yevlakh", "lon": 47.0, "lat": 40.9, "kind": "city"}]
    hs = an.find_hotspots(px, places)
    assert [(h["kind"], h["name"]) for h in hs] == [("Subsiding", "Ganja"), ("Uplift", "Yevlakh")]   # slow cluster ignored
    assert hs[0]["stats"]["n"] == 10 and hs[0]["id"] == "H-01"


def test_hotspots_ignore_unreliable_and_small_groups():
    px = _px(10, 46.0, 40.5, -15.0)
    px.loc[:6, "reliable"] = False
    assert an.find_hotspots(px, []) == []


def test_velocity_stats_empty_and_basic():
    assert an.velocity_stats(np.array([]))["n"] == 0
    s = an.velocity_stats(np.array([1.0, 2.0, 3.0, 4.0]))
    assert s["mean"] == 2.5 and s["min"] == 1.0 and s["max"] == 4.0
