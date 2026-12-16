import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fastapi", reason="demo app extras not installed: pip install -e \".[app]\"")
from fastapi.testclient import TestClient  # noqa: E402

from app.backend.main import create_app  # noqa: E402


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    d = tmp_path_factory.mktemp("appdata")
    dates = np.array(["2020-01-01", "2020-01-13", "2020-01-25"], dtype="datetime64[D]")
    pixels = pd.DataFrame({"area": "A", "pixel_id": [1, 2], "lon": [45.0, 45.1], "lat": [40.3, 40.4],
                           "velocity_mm_yr": [-12.0, 3.0], "quality": [0.9, 0.2], "quality_flag": ["high", "low"],
                           "filled_frac": [0.0, 0.2], "reliable": [True, False], "split": ["test", "train"]})
    rows = []
    for kind in ("backtest", "forecast"):
        for h in (1, 2):
            rows.append(dict(area="A", pixel_id=1, kind=kind, origin_date=dates[1], h=h,
                             target_date=dates[1] + np.timedelta64(12 * h, "D"), d_last_mm=5.0,
                             pred_change_mm=-1.0 * h, base_change_mm=0.0,
                             obs_change_mm=np.nan if kind == "forecast" else -0.5 * h,
                             lo_change_mm=-2.0 * h, hi_change_mm=0.5 * h))
    pixels.to_parquet(d / "pixels.parquet")
    pd.DataFrame(rows).to_parquet(d / "predictions.parquet")
    np.savez(d / "series_A.npz", pixel_id=np.array([1, 2]), dates=dates,
             disp=np.array([[0, 2, np.nan], [0, 1, 1]], np.float32), filled=np.zeros((2, 3), np.uint8))
    (d / "meta.json").write_text(json.dumps({"areas": {"A": {"name": "A", "bbox": [0, 0, 1, 1]}}, "disclaimer": "D.",
                                             "attribution": "CNES/FLATSIM", "data_notice": "SYNTHETIC"}))
    return TestClient(create_app(d))


def test_meta_and_pixels(client):
    assert client.get("/api/meta").json()["disclaimer"] == "D."
    px = client.get("/api/pixels?area=A").json()
    assert px["id"] == [1, 2] and px["v"] == [-12.0, 3.0] and px["reliable"] == [1, 0]
    assert client.get("/api/meta").json()["epochs"]["A"]["n"] == 3


def test_pixel_detail_has_history_backtest_forecast(client):
    j = client.get("/api/pixel/A/1").json()
    assert j["history"]["disp_mm"] == [0.0, 2.0, None]
    assert j["backtest"]["observed_mm"] == [4.5, 4.0] and j["backtest"]["model_mm"] == [4.0, 3.0]
    assert j["forecast"]["observed_mm"] == [None, None]
    assert client.get("/api/pixel/A/2").json()["forecast"] is None


def test_unknown_pixel_404(client):
    assert client.get("/api/pixel/A/999").status_code == 404


def test_ranking_orders_by_abs_velocity_and_csv(client):
    r = client.get("/api/ranking?area=A&reliable_only=false").json()
    assert [x["pixel_id"] for x in r] == [1, 2]
    csv = client.get("/api/ranking.csv?area=A&reliable_only=false")
    assert csv.headers["content-type"].startswith("text/csv")
    assert csv.text.splitlines()[0].startswith("# ") and "pixel_id" in csv.text
    assert "CNES/FLATSIM" in csv.text and "SYNTHETIC" in csv.text


def test_cumulative_matrix_matches_pixel_order(client):
    r = client.get("/api/cumulative/A")
    arr = np.frombuffer(r.content, dtype="<i2").reshape(int(r.headers["x-rows"]), int(r.headers["x-cols"]))
    assert arr.shape == (2, 3)
    assert arr[0].tolist() == [0, 20, -32768]      # tenths of mm, NaN -> sentinel
    assert arr[1].tolist() == [0, 10, 10]
    assert client.get("/api/cumulative/Z").status_code == 404


def test_area_endpoint_counts_pixels_inside_polygon(client):
    box = [[44.9, 40.2], [45.05, 40.2], [45.05, 40.35], [44.9, 40.35]]   # contains pixel 1 only
    j = client.post("/api/area", json={"area": "A", "polygon": box}).json()
    assert j["pixel_ids"] == [1] and j["stats"]["n"] == 1 and j["km2"] > 0
    assert j["series"]["mean_mm"] == [0.0, 2.0, None]
    empty = client.post("/api/area", json={"area": "A", "polygon": [[10, 10], [11, 10], [11, 11]]}).json()
    assert empty["stats"]["n"] == 0 and empty["series"] is None


def test_area_endpoint_rejects_bad_polygon(client):
    assert client.post("/api/area", json={"area": "A", "polygon": [[0, 0], [1, 1]]}).status_code == 422
    assert client.post("/api/area", json={"area": "Z", "polygon": [[0, 0], [1, 0], [1, 1]]}).status_code == 404


def test_hotspots_empty_when_few_fast_pixels(client):
    assert client.get("/api/hotspots?area=A").json() == []


def test_forecast_map_aligned_to_pixel_order(client):
    px = client.get("/api/pixels", params={"area": "A"}).json()
    f = client.get("/api/forecast/A").json()
    assert f["horizons"] == [1, 2] and len(f["dates"]) == 2
    assert len(f["model"][0]) == len(px["id"])
    i1, i2 = px["id"].index(1), px["id"].index(2)
    assert f["model"][1][i1] == -2.0 and f["lo"][1][i1] == -4.0 and f["hi"][1][i1] == 1.0
    assert f["model"][0][i2] is None  # pixel 2 has no forecast
    b = client.get("/api/forecast/A", params={"kind": "backtest"}).json()
    assert b["observed"][0][i1] == -0.5
    assert client.get("/api/forecast/Z").status_code == 404
