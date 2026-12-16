import numpy as np

from cryon import windows as W
from cryon.fm import data as FD


def test_context_is_mm_and_ends_at_zero(windows):
    for d in windows.values():
        c = FD.context_mm(d)
        assert c.shape == (len(d["X"]), 30) and c.dtype == np.float32
        assert np.allclose(c[:, -1], 0.0)
        np.testing.assert_allclose(c, d["X"][:, :, 0] * float(d["scale"]), rtol=1e-5, atol=1e-5)


def test_future_paths_match_targets_at_horizons(area, windows):
    d = windows["train"]
    p = FD.future_paths(area["cube"], d)
    assert p.shape == (len(d["X"]), 15)
    got, m = FD.to_change(p), d["y_mask"]
    np.testing.assert_allclose(got[m], d["y"][m], atol=1e-3)
    assert not np.isnan(got[m]).any()


def test_future_paths_nan_where_filled(area, windows):
    d = windows["train"]
    cube = area["cube"]
    rows = {int(q): i for i, q in enumerate(cube.pixel_id)}
    p = FD.future_paths(cube, d)
    rng = np.random.default_rng(0)
    for k in rng.choice(len(p), 300, replace=False):
        r, t0 = rows[int(d["pixel_id"][k])], int(d["t0"][k])
        for s in range(15):
            if cube.filled[r, t0 + 1 + s]:
                assert np.isnan(p[k, s])


def test_long_context_never_reads_after_t0(area, windows):
    d = windows["val"]
    cube = area["cube"]
    rows = {int(q): i for i, q in enumerate(cube.pixel_id)}
    rng = np.random.default_rng(1)
    for k in rng.choice(len(d["t0"]), 25, replace=False):
        one = {key: (v[k:k + 1] if isinstance(v, np.ndarray) and v.ndim and len(v) == len(d["t0"]) else v)
               for key, v in d.items()}
        base = FD.long_context_mm(cube, one, 60)
        poisoned = cube.subset(np.arange(len(cube.pixel_id)))
        poisoned.disp = cube.disp.copy()
        poisoned.disp[rows[int(one["pixel_id"][0])], int(one["t0"][0]) + 1:] = 1e9
        again = FD.long_context_mm(poisoned, one, 60)
        np.testing.assert_array_equal(np.nan_to_num(base, nan=-1.0), np.nan_to_num(again, nan=-1.0))


def test_long_context_30_equals_window_context(area, windows):
    d = windows["test"]
    lc = FD.long_context_mm(area["cube"], d, 30)
    np.testing.assert_allclose(lc, FD.context_mm(d), atol=1e-3)


def test_long_context_pads_left_with_nan(area, windows):
    d = windows["train"]
    lc = FD.long_context_mm(area["cube"], d, 400)
    assert np.isnan(lc[:, 0]).all() and not np.isnan(lc[:, -1]).any()
