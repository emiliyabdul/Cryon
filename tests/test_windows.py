import numpy as np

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
