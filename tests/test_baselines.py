import numpy as np
import pytest

from cryon import baselines as B

H = B.HORIZONS


def line(slope, n=30):
    t = np.arange(-(n - 1), 1, dtype=float)
    return (slope * t)[None, :]


@pytest.mark.parametrize("k", [6, 15, 30])
def test_linear_exact_on_straight_line(k):
    assert np.allclose(B.linear(line(0.7), k), 0.7 * H)


def test_trend_seasonal_exact_on_straight_line():
    assert np.allclose(B.trend_seasonal(line(-1.3)), -1.3 * H, atol=1e-6)


def test_trend_seasonal_recovers_annual_cycle():
    t = np.arange(-29, 1, dtype=float)
    w = 2 * np.pi * 12 / 365.25
    series = (0.5 * t + 3 * np.sin(w * t + 0.4))[None]
    series = series - series[:, -1:]
    truth = 0.5 * H + 3 * np.sin(w * H + 0.4) - 3 * np.sin(0.4)
    assert np.allclose(B.trend_seasonal(series), truth, atol=1e-6)


def test_constant_gives_zero_change():
    c = np.zeros((1, 30))
    for out in (B.persistence(c), B.linear(c, 15), B.mean_last(c, 6), B.trend_seasonal(c)):
        assert np.allclose(out, 0)


def test_mean_last_values():
    rel = np.arange(-29.0, 1.0)[None]
    assert np.allclose(B.mean_last(rel, 3), -1.0)


def test_ridge_learns_linear_map():
    rng = np.random.default_rng(0)
    rel = rng.normal(size=(400, 30))
    y = np.column_stack([rel[:, -1] * 0 + rel[:, -2] * j for j in range(1, 6)])
    m = B.RidgeBaseline(0.1).fit(rel, y, np.ones_like(y, bool))
    assert np.abs(m.predict(rel) - y).mean() < 0.05


def test_run_baselines_picks_on_validation(windows):
    res = B.run_baselines(windows["train"], windows["val"], windows["test"])
    assert res["_best"] in B.PARAMS
    for fam in B.PARAMS:
        assert res[fam]["preds"]["test"].shape == windows["test"]["y"].shape
