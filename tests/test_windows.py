import numpy as np

from cryon import windows as W

H = np.array([1, 2, 3, 8, 15])
NAMES = ("train", "val", "test")


def test_shapes_and_keys(windows):
    for d in windows.values():
        n = len(d["X"])
        assert d["X"].shape == (n, 30, 2) and d["y"].shape == (n, 5) and d["y_mask"].shape == (n, 5)
        for k in ("d_last", "t0", "t0_date", "pixel_id", "block_id", "lon", "lat", "quality", "scale"):
            assert k in d


def test_inputs_end_at_zero_and_scale_shared(windows):
    assert len({float(d["scale"]) for d in windows.values()}) == 1
    for d in windows.values():
        assert np.allclose(d["X"][:, -1, 0], 0.0)


def test_no_input_after_t0_and_targets_match(area, windows):
    cube = area["cube"]
    rows = {int(p): i for i, p in enumerate(cube.pixel_id)}
    rng = np.random.default_rng(0)
    for d in windows.values():
        for k in rng.choice(len(d["X"]), 200, replace=False):
            r, t0 = rows[int(d["pixel_id"][k])], int(d["t0"][k])
            assert d["t0_date"][k] == cube.dates[t0]
            inp = cube.disp[r, t0 - 29 : t0 + 1]
            assert np.isclose(d["d_last"][k], inp[-1])
            rel = d["X"][k, :, 0] * float(d["scale"])
            assert np.allclose(rel, inp - inp[-1], atol=1e-3)
            for j, h in enumerate(H):
                if d["y_mask"][k, j]:
                    assert np.isclose(d["y"][k, j], cube.disp[r, t0 + h] - inp[-1], atol=1e-3)


def test_targets_inside_own_period(area, windows):
    for (a, b), d in zip(area["split"].bounds, windows.values()):
        assert d["t0"].min() + 1 >= a and d["t0"].max() + 15 < b


def test_filled_targets_never_scored(area, windows):
    cube = area["cube"]
    rows = {int(p): i for i, p in enumerate(cube.pixel_id)}
    for d in windows.values():
        for k in range(0, len(d["X"]), 37):
            r, t0 = rows[int(d["pixel_id"][k])], int(d["t0"][k])
            for j, h in enumerate(H):
                if cube.filled[r, t0 + h]:
                    assert not d["y_mask"][k, j]


def test_filled_runs_limited(windows):
    for d in windows.values():
        fl = d["X"][:, :, 1] > 0.5
        run = np.zeros(len(fl), int); best = run.copy()
        for j in range(30):
            run = (run + 1) * fl[:, j]; best = np.maximum(best, run)
        assert best.max() <= 3


def test_resample_never_uses_future():
    from cryon.preprocess import resample
    dates = np.array(["2020-01-01", "2020-01-13", "2020-01-25"], dtype="datetime64[D]")
    disp = np.array([[1.0, 2.0, 3.0]], np.float32)
    grid = np.array(["2020-01-01", "2020-01-12", "2020-01-24"], dtype="datetime64[D]")
    v, f = resample(disp, dates, grid, 12)
    assert v.tolist() == [[1.0, 1.0, 2.0]] and f.tolist() == [[False, False, False]]


def test_resample_marks_stale_as_filled():
    from cryon.preprocess import resample
    dates = np.array(["2020-01-01", "2020-03-01"], dtype="datetime64[D]")
    grid = np.array(["2020-01-01", "2020-01-13", "2020-02-24"], dtype="datetime64[D]")
    v, f = resample(np.array([[5.0, np.nan]], np.float32), dates, grid, 12)
    assert f.tolist() == [[False, False, True]] and v[0, 2] == 5.0


def test_neighbour_series_is_annulus_mean():
    from cryon.io import Cube
    # 4 pixels on a line at 0, 1, 3, 10 km
    x = np.array([0.0, 1.0, 3.0, 10.0])
    disp = np.array([[0, 1], [10, 11], [20, 21], [99, 99]], np.float32)
    c = Cube(name="t", dates=np.array(["2020-01-01", "2020-01-13"], "datetime64[D]"), disp=disp,
             filled=np.zeros_like(disp, bool), lon=x, lat=x, quality=x, x_km=x, y_km=np.zeros(4),
             pixel_id=np.arange(4))
    n = W.neighbour_series(c, 1.5, 6.0)
    np.testing.assert_allclose(n[0], disp[2])          # only pixel 2 lies 1.5-6 km from pixel 0
    np.testing.assert_allclose(n[1], disp[2])          # pixel 2 is 2 km away; pixel 0 is too close
    np.testing.assert_allclose(n[2], (disp[0] + disp[1]) / 2)
    assert np.isnan(n[3]).all()                        # no neighbour in range


def test_windows_carry_neighbour_channel_without_future(windows, cfg):
    for d in windows.values():
        assert d["Xn"].shape == d["X"].shape[:2] + (1,)
        np.testing.assert_allclose(d["Xn"][:, -1, 0], 0.0, atol=1e-6)  # relative to its own last (t0) value
        assert np.isfinite(d["Xn"]).all()
        assert W.model_input(d, {"spatial": True}).shape[2] == 3
        assert W.model_input(d, {}).shape[2] == 2
