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


def test_loop_closure_masks_unwrapping_error_only_in_bad_ifg():
    from cryon.licsar import loop_closure
    pairs, ep = _network(n_ep=6, links=2)
    rng = np.random.default_rng(2)
    truth = np.cumsum(rng.normal(0, 3, (200, len(ep))), axis=1)
    idx = {str(e).replace("-", ""): i for i, e in enumerate(ep)}
    obs = np.stack([truth[:, idx[p[9:]]] - truth[:, idx[p[:8]]] for p in pairs]).astype(np.float32)
    bad = pairs.index(f"{str(ep[2]).replace('-', '')}_{str(ep[4]).replace('-', '')}")
    err = obs.copy()
    err[bad, :4] += 27.7  # one phase cycle in 2 % of the cells: those cells are masked, the ifg stays
    lc = loop_closure(err, pairs, cell_thr=13.9, ifg_thr=6.6)
    assert lc["cell_mask"][bad, :4].all() and not lc["cell_mask"][bad, 4:].any()
    others = [k for k in range(len(pairs)) if k != bad]
    assert not lc["cell_mask"][others].any()  # the other ifgs of that loop have good loops elsewhere
    assert not lc["bad_ifg"].any()
    err[bad, :40] += 27.7  # 20 % of the cells: loop RMS ~12 mm, the whole ifg is dropped
    lc = loop_closure(err, pairs, cell_thr=13.9, ifg_thr=6.6)
    assert np.flatnonzero(lc["bad_ifg"]).tolist() == [bad]


def test_weighted_inversion_downweights_a_noisy_interferogram():
    pairs, ep = _network(n_ep=8, links=3)
    truth = np.tile(np.arange(len(ep), dtype=float), (3, 1))
    idx = {str(e).replace("-", ""): i for i, e in enumerate(ep)}
    obs = np.stack([truth[:, idx[p[9:]]] - truth[:, idx[p[:8]]] for p in pairs]).astype(np.float32)
    obs[4] += 10.0
    w = np.ones_like(obs)
    w[4] = 1e-3
    plain = invert(obs, pairs, ep, gamma=1e-4)
    weighted = invert(obs, pairs, ep, gamma=1e-4, weights=w)
    assert np.abs(weighted - truth).max() < 0.05 < np.abs(plain - truth).max()


def _write_tif(path, a):
    import rasterio
    from rasterio.transform import from_origin
    with rasterio.open(path, "w", driver="GTiff", height=a.shape[0], width=a.shape[1], count=1, dtype="float32",
                       crs="EPSG:4326", transform=from_origin(45.0, 41.0, 0.001, 0.001)) as r:
        r.write(a.astype(np.float32), 1)


def test_read_area_gacos_and_loop_closure(tmp_path):
    from cryon.licsar import read_area
    pairs, ep = _network(n_ep=6, links=2)
    days = [str(e).replace("-", "") for e in ep]
    geoc, gdir = tmp_path / "GEOC", tmp_path / "GACOS"
    gdir.mkdir()
    yy, xx = np.mgrid[0:50, 0:50] / 50.0
    rng = np.random.default_rng(3)
    tropo = {}
    for d in days:  # smooth, non-planar delay per epoch (rad)
        a, b, c = rng.normal(0, 2, 3)
        tropo[d] = a * np.sin(3 * xx + b) * np.cos(2 * yy + c)
        _write_tif(gdir / f"{d}.sltd.geo.tif", tropo[d])
    bad = f"{days[2]}_{days[4]}"
    for p in pairs:
        (geoc / p).mkdir(parents=True)
        unw = tropo[p[9:]] - tropo[p[:8]] + 10.0
        if p == bad:
            unw[:10, :10] += 2 * np.pi
        _write_tif(geoc / p / f"{p}.geo.unw.tif", unw)
        _write_tif(geoc / p / f"{p}.geo.cc.tif", np.full((50, 50), 255.0))
    cfg = {"multilook": 5, "min_coherence": 0.3, "min_valid_frac": 0.5, "wavelength_m": 0.05546576,
           "loop_closure": True, "loop_ifg_rad": 1.5, "loop_cell_rad": np.pi, "gacos": "auto",
           "weighted_inversion": True}
    r = read_area(geoc, "F", pairs, (45.0, 40.95, 45.05, 41.0), cfg)
    k = pairs.index(bad)
    cells = np.isnan(r["obs"][k]).reshape(10, 10)
    assert cells[:2, :2].all() and cells.sum() == 4  # the 2 x 2 cells with the unwrapping error
    assert r["info"]["gacos"]["used"]
    assert r["noise"]["gacos"] < 0.05 < r["noise"]["loop_closure"]
    assert np.isnan(r["weights"][k]).sum() == 4 and abs(np.nanmedian(r["weights"]) - 1) < 1e-6


def test_run_tag_paths(monkeypatch):
    import pytest
    from cryon.config import REPO, get_paths
    monkeypatch.setenv("CRYON_RUN", "v2")
    p = get_paths()
    assert p.root == REPO / "runs" / "v2" and p.splits == REPO / "runs" / "v2" / "splits"
    monkeypatch.setenv("CRYON_RUN", "../x")
    with pytest.raises(SystemExit):
        get_paths()
    monkeypatch.delenv("CRYON_RUN")
    assert get_paths().root == REPO


def test_report_metrics_perfect_and_persistence():
    from cryon.report import metrics
    rng = np.random.default_rng(4)
    y = rng.normal(0, 8, (500, 5))
    m = np.ones_like(y, bool)
    r = metrics(y.copy(), y, m)
    assert r["mae"][0] == 0 and r["r2"][0] == 1 and r["within_5mm_main"] == 1 and r["direction_acc"][0] == 1
    z = metrics(np.zeros_like(y), y, m)
    assert z["direction_acc"][0] == 0 and abs(z["r2"][0]) < 0.05


def test_spatial_highpass_removes_regional_field_and_keeps_local_bowl():
    from cryon.licsar import spatial_highpass
    g = np.arange(0, 0.4, 0.005)  # 80 x 80 pixels of ~0.5 km
    lon, lat = (a.ravel() + b for a, b in zip(np.meshgrid(g, g), (46.0, 40.5)))
    x, y = (lon - 46.2) * 85, (lat - 40.7) * 111  # km from the centre
    rng = np.random.default_rng(5)
    disp = np.empty((len(lon), 6), np.float32)
    bowl = -20.0 * np.exp(-(x ** 2 + y ** 2) / (2 * 0.8 ** 2))  # ~2 km wide bowl, -20 mm
    for e in range(6):  # long-wavelength atmosphere per date (~40 km), plus the bowl growing in time
        a, b = rng.normal(0, 10, 2)
        disp[:, e] = a * np.sin(x / 25 + b) + 0.2 * e * bowl
    disp[5, 3] = np.nan
    out = spatial_highpass(disp, lon, lat, radius_km=10, min_pixels=50)
    far = np.hypot(x, y) > 8
    interior = (np.abs(x) < 12) & (np.abs(y) < 12)
    assert np.nanstd(out[far & interior]) < 0.25 * np.nanstd(disp[far & interior])  # atmosphere mostly gone
    centre = np.argmin(np.hypot(x, y))
    np.testing.assert_allclose(out[centre, 5], -20.0, atol=2.0)  # bowl kept
    assert np.isnan(out[5, 3])


def test_highpass_note_only_when_filter_was_used(tmp_path):
    import json
    from cryon.config import Paths
    from cryon.predict import highpass_note
    p = Paths(tmp_path, tmp_path / "splits")
    assert highpass_note(p) == ""
    p.raw.mkdir(parents=True)
    (p.raw / "licsar_manifest.json").write_text(json.dumps({"settings": {"highpass_km": 10}}))
    assert "within 10 km" in highpass_note(p)
    (p.raw / "licsar_manifest.json").write_text(json.dumps({"settings": {}}))
    assert highpass_note(p) == ""
