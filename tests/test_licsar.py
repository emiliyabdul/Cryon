import numpy as np

from cryon.licsar import epochs_of, invert


def _network(n_ep=12, links=3):
    days = np.datetime64("2018-01-01") + np.arange(n_ep) * 12
    names = [str(d).replace("-", "") for d in days]
    pairs = [f"{names[i]}_{names[j]}" for i in range(n_ep) for j in range(i + 1, min(i + 1 + links, n_ep))]
    return pairs, epochs_of(pairs)


def test_invert_recovers_exact_series():
    pairs, ep = _network()
    rng = np.random.default_rng(0)
    truth = np.cumsum(rng.normal(0, 3, (5, len(ep))), axis=1)
    truth -= truth[:, :1]
    idx = {str(e).replace("-", ""): i for i, e in enumerate(ep)}
    obs = np.stack([truth[:, idx[p[9:]]] - truth[:, idx[p[:8]]] for p in pairs]).astype(np.float32)
    d = invert(obs, pairs, ep, gamma=1e-4, chunk=2)
    np.testing.assert_allclose(d, truth, atol=1e-2)


def test_unobserved_epoch_is_nan_and_gap_is_bridged():
    pairs, ep = _network(links=1)  # chain: each epoch only linked to the next
    truth = np.tile(np.arange(len(ep), dtype=float) * 2.0, (1, 1))  # 2 mm per step
    idx = {str(e).replace("-", ""): i for i, e in enumerate(ep)}
    obs = np.stack([truth[:, idx[p[9:]]] - truth[:, idx[p[:8]]] for p in pairs]).astype(np.float32)
    k = 6  # drop both links touching epoch 6: network splits in two
    obs[k - 1] = np.nan
    obs[k] = np.nan
    d = invert(obs, pairs, ep, gamma=1e-4)
    assert np.isnan(d[0, k])
    assert np.isfinite(np.delete(d[0], k)).all()
    # both halves keep exact internal differences; the trend constraint ties them together
    np.testing.assert_allclose(np.diff(d[0, :k]), 2.0, atol=1e-3)
    np.testing.assert_allclose(np.diff(d[0, k + 1:]), 2.0, atol=1e-3)
    np.testing.assert_allclose(d[0, -1], truth[0, -1], atol=0.5)


def test_list_pairs_skips_non_tiff(tmp_path):
    from cryon.licsar import list_pairs
    for pair, head in [("20180101_20180113", b"II*\x00rest"), ("20180113_20180125", b"<html>error")]:
        (tmp_path / pair).mkdir()
        for ext in ("unw", "cc"):
            (tmp_path / pair / f"{pair}.geo.{ext}.tif").write_bytes(head if ext == "unw" else b"II*\x00")
    assert list_pairs(tmp_path, "20170101", "20221231") == ["20180101_20180113"]


def test_remove_fit_removes_ramp_and_height_but_keeps_local_signal():
    from cryon.licsar import _design, remove_fit
    rng = np.random.default_rng(1)
    lon, lat = rng.uniform(45, 47, 4000), rng.uniform(40, 41, 4000)
    hgt = rng.uniform(0, 2000, 4000)
    local = np.zeros(4000)
    local[:100] = -30.0  # a subsidence bowl in 2.5 % of cells
    v = 5 * (lon - 46) - 8 * (lat - 40.5) + 6 * hgt / 1000 + local + rng.normal(0, 1, 4000)
    G = _design(lon, lat, hgt, {"remove_ramp": True, "tropo_height": True})
    out = remove_fit(v, G)
    out -= np.median(out)
    assert np.std(out[100:]) < 1.2                     # ramp and height term gone
    np.testing.assert_allclose(out[:100].mean(), -30, atol=1.5)  # local signal kept


def test_design_is_none_when_switched_off():
    from cryon.licsar import _design
    x = np.arange(10.0)
    assert _design(x, x, x, {}) is None
