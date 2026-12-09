"""Foundation-model runners with fake pipelines (no weights, no transformers)."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from cryon.config import Paths, data_cfg
from cryon.fm import chronos2 as CH
from cryon.fm import common as C
from cryon.fm import evaluate_fm as EF
from cryon.fm import heads as HD
from cryon.fm import moment as MO
from cryon.fm.data import context_mm, covariates, future_covariates
from cryon.windows import neighbour_series


class FakePipe:
    """Median = repeat the last value (0), 0.1/0.9 = median -/+ 5 mm. Records the inputs it saw."""

    def __init__(self):
        self.model = torch.nn.Linear(2, 2)
        self.seen = []

    def predict_quantiles(self, x, prediction_length, quantile_levels, batch_size=256):
        self.seen.append(x)
        n = len(x) if isinstance(x, list) else x.shape[0]
        base = torch.zeros(n, 1, prediction_length, 3)
        base[..., 0] -= 5
        base[..., 2] += 5
        return [base[i] for i in range(n)], [base[i, :, :, 1] for i in range(n)]

    def embed(self, x, batch_size=256, context_length=None):
        n = x.shape[0]
        return [torch.ones(1, 3, 4) * i for i in range(n)], [(0, 1)] * n


@pytest.fixture()
def paths(tmp_path, area, windows):
    p = Paths(tmp_path, tmp_path / "splits")
    p.processed.mkdir(parents=True)
    for a in ("A", "B"):
        area["cube"].save(p.processed / f"cube_{a}.npz")
        for split, d in windows.items():
            np.savez_compressed(p.processed / f"{a}_{split}.npz", **d)
    return p


@pytest.fixture(autouse=True)
def reset_state():
    C.SMOKE = False
    CH.OVERRIDE.clear()
    yield
    C.SMOKE = False
    CH.OVERRIDE.clear()


@pytest.fixture()
def fake(monkeypatch):
    f = FakePipe()
    monkeypatch.setattr(CH, "load_pipeline", lambda src, dev: f)
    return f


def test_forecast_shape_with_and_without_covariates():
    ctx = np.zeros((7, 30), np.float32)
    assert CH.forecast(FakePipe(), ctx, batch_size=4, chunk=3).shape == (7, 15, 3)
    fp = FakePipe()
    out = CH.forecast(fp, ctx, {"neigh": np.ones((7, 30), np.float32)}, chunk=4)
    assert out.shape == (7, 15, 3)
    first = fp.seen[0][0]
    assert first["target"].shape == (30,) and first["past_covariates"]["neigh"].shape == (30,)


def test_zeroshot_json_keys_and_variants(paths, fake):
    CH.zeroshot(paths, "val", [30, 60], ["none", "neigh", "neighfill"], "cpu")
    d = paths.metrics / "fm"
    r = json.loads((d / "E1_chronos2_zs_s0_val.json").read_text())
    for k in ("run", "exp", "model", "seed", "split", "test_area", "n_windows", "scale", "mae", "rmse",
              "mae_main", "mae_by_quality", "blocks", "abs_sum", "sq_sum", "count"):
        assert k in r
    assert len(r["coverage_80"]) == 5 and len(r["mae_by_motion"]) == 3
    for name in ("E2_chronos2_zs_c60_s0_val", "E1_chronos2_zs_neigh_s0_val", "E2_chronos2_zs_neighfill_s0_val"):
        assert (d / f"{name}.json").exists()
    z = np.load(d / "E1_chronos2_zs_s0_val_pred.npz")
    assert z["pred"].shape == (r["n_windows"], 5)


def test_zeroshot_median_is_the_point_forecast(paths, fake, windows):
    CH.zeroshot(paths, "val", [30], ["none"], "cpu")
    r = json.loads((paths.metrics / "fm" / "E1_chronos2_zs_s0_val.json").read_text())
    d = windows["val"]
    expect = (np.abs(d["y"]) * d["y_mask"])[:, :3].sum() / d["y_mask"][:, :3].sum()
    assert r["mae_main"] == pytest.approx(float(expect), rel=1e-4)


def test_final_guard():
    with pytest.raises(SystemExit):
        C.guard("test", False)
    C.guard("test", True)
    C.guard("val", False)


def test_smoke_uses_separate_dir(paths, fake):
    C.SMOKE = True
    CH.zeroshot(paths, "val", [30], ["none"], "cpu", limit=50)
    assert (paths.metrics / "fm_smoke" / "E1_chronos2_zs_s0_val.json").exists()
    assert not (paths.metrics / "fm").exists()


def test_time_split_disjoint(windows):
    a, b = CH._time_split(windows["train"], 0.85)
    assert a["t0"].max() < b["t0"].min()
    assert len(a["X"]) + len(b["X"]) == len(windows["train"]["X"])


def test_future_covariates_values_and_no_late_reads(area, windows):
    cube, d = area["cube"], windows["train"]
    w = data_cfg()["windows"]
    nb = neighbour_series(cube, w["neigh_inner_km"], w["neigh_outer_km"])
    rows = {int(q): i for i, q in enumerate(cube.pixel_id)}
    k = 0
    r, t0 = rows[int(d["pixel_id"][k])], int(d["t0"][k])
    poisoned = nb.copy()
    poisoned[:, t0 + 16 :] = 1e9
    one = {kk: (v[k : k + 1] if isinstance(v, np.ndarray) and v.ndim and len(v) == len(d["X"]) else v) for kk, v in d.items()}
    fut = future_covariates(cube, poisoned, one)
    assert np.nanmax(np.abs(fut["neigh"])) < 1e8
    if np.isfinite(nb[r, t0]):
        np.testing.assert_allclose(fut["neigh"][0, 2], nb[r, t0 + 3] - nb[r, t0], atol=1e-4)
    np.testing.assert_array_equal(fut["filled"][0], cube.filled[r, t0 + 1 : t0 + 16].astype(np.float32))


def test_covariates_match_window_channels(windows):
    d = windows["val"]
    cv = covariates(d, "neighfill")
    np.testing.assert_allclose(cv["neigh"], d["Xn"][:, :, 0] * float(d["scale"]), rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(cv["filled"], d["X"][:, :, 1])
    assert covariates(d, "none") == {}


def _cfgdir(tmp_path, monkeypatch, body):
    cfgdir = tmp_path / "cfg"
    (cfgdir / "fm").mkdir(parents=True)
    (cfgdir / "fm" / "chronos2_ft.yaml").write_text(body)
    monkeypatch.setattr(CH, "CONFIGS", cfgdir)
    monkeypatch.setattr(CH, "run_tag", lambda: "v2")
    return cfgdir


def test_select_freezes_lr_per_area_and_covariates(paths, monkeypatch, tmp_path):
    cfgdir = _cfgdir(tmp_path, monkeypatch, "grid_lr: [1.0e-5, 5.0e-5]\nseeds: [0]\n")
    assert CH.ft_cfg(paths).get("lr_A") is None
    d = C.fm_dir(paths)
    vals = {"E1_chronos2_ft_lr1e-05_s0": 3.0, "E1_chronos2_ft_lr5e-05_s0": 3.2,
            "E2_chronos2_ft_lr1e-05_s0": 2.9, "E2_chronos2_ft_lr5e-05_s0": 2.7,
            "E1_chronos2_zs_neigh_s0": 3.1, "E2_chronos2_zs_neigh_s0": 2.8,
            "E1_chronos2_zs_neighfill_s0": 3.0, "E2_chronos2_zs_neighfill_s0": 2.8}
    for name, mae in vals.items():
        (d / f"{name}_val.json").write_text(json.dumps({"mae_main": mae}))
    sel = CH.select_cfg(paths)
    assert (sel["lr_A"], sel["lr_B"], sel["cov_ft"]) == (1e-5, 5e-5, "neighfill")
    assert (cfgdir / "fm" / "chronos2_ft_selected_v2.yaml").exists()
    assert CH.ft_cfg(paths)["lr_B"] == 5e-5


def test_plan_runs_cover_everything(paths):
    cfg = {"lr_A": 1e-5, "lr_B": 5e-5, "cov_ft": "neigh", "seeds": [0, 1, 2], "lora": True,
           "lora_extra_lr": [1e-4]}
    runs = CH.plan_runs(paths, cfg)
    assert len(runs) == 6 * 3 + 2
    lora = [r for r in runs if r.get("lora")]
    assert [r["lr"] for r in lora] == [1e-5, 1e-4]
    assert [CH.lora_model(r["lr"], cfg) for r in lora] == ["chronos2_lora", "chronos2_lora_lr0.0001"]
    e4 = [r for r in runs if r["exp"] == "E4"]
    assert all("E1_lr1e-05" in str(r["init"]) and r["lr"] == 5e-5 for r in e4)
    assert sum(r.get("cov") == "neigh" for r in runs) == 6
    with pytest.raises(SystemExit):
        CH.plan_runs(paths, {"seeds": [0]})


class FakeFt(FakePipe):
    seen_fit: dict = {}

    def fit(self, inputs, prediction_length, **kw):
        FakeFt.seen_fit = {"inputs": inputs, "pl": prediction_length, "kw": kw}
        out = FakeFt()
        out.model.save_pretrained = lambda p: (Path(p) / "config.json").write_text("{}")
        return out


SMALL = {"max_steps": 10, "eval_every": 5, "patience": 2, "batch_size": 8, "n_train": 100, "n_val_eval": 50,
         "finetune_frac": 0.1, "finetune_seed": 42, "fit_time_frac": 0.85}


@pytest.mark.parametrize("cov", ["none", "neighfill"])
def test_finetune_with_fake_fit(paths, monkeypatch, cov):
    monkeypatch.setattr(CH, "load_pipeline", lambda src, dev: FakeFt())
    out = CH.finetune(paths, "E1", 0, 1e-5, "cpu", cov=cov, limit=300, cfg=SMALL)
    assert (out / "model" / "config.json").exists() and (out / "train_log.json").exists()
    s = FakeFt.seen_fit
    assert s["pl"] == 15 and s["kw"]["min_past"] == 30 and s["kw"]["context_length"] == 30
    first = s["inputs"][0]
    if cov == "none":
        assert len(first) == 45
    else:
        assert len(first["target"]) == 45
        assert set(first["past_covariates"]) == {"neigh", "filled"}
        assert all(len(v) == 45 for v in first["past_covariates"].values())
    assert CH.finetune(paths, "E1", 0, 1e-5, "cpu", cov=cov, limit=300, cfg=SMALL) == out  # skipped
    with pytest.raises(SystemExit):  # E4 needs its E1 model
        CH.finetune(paths, "E4", 1, 1e-5, "cpu", limit=300, cfg=SMALL, init=tmp_missing(paths))


def tmp_missing(paths):
    return paths.root / "no_such_model"


def test_chronos_embed_and_pool(paths, fake):
    v = CH.pool(torch.arange(24, dtype=torch.float32).reshape(1, 3, 8))
    assert v.shape == (16,)
    CH.embed(paths, [30], "cpu", limit=200)
    z = np.load(HD.cache_path(paths, "chronos2emb30", "A", "val"))
    assert z["emb"].shape == (len(z["idx"]), 8)


def test_moment_padding_and_mask():
    ctx = np.arange(1, 31, dtype=np.float32)[None].repeat(2, 0)
    ctx[1, :5] = np.nan
    x, m = MO.pad(ctx)
    assert x.shape == (2, 1, 512) and m.shape == (2, 512)
    assert m[:, :482].sum() == 0 and (m[0, 482:] == 1).all()
    assert m[1, 482:487].sum() == 0 and (m[1, 487:] == 1).all()
    assert torch.isfinite(x).all() and x[0, 0, -1] == 30


def test_heads_end_to_end(paths):
    for area in ("A", "B"):
        for split in ("train", "val", "test"):
            d = C.load(paths, area, split)
            e = np.random.default_rng(0).normal(size=(len(d["X"]), 16)).astype(np.float16)
            e[:, 0] = (context_mm(d)[:, -5] / 5).astype(np.float16)
            out = HD.cache_path(paths, "moment256", area, split)
            out.parent.mkdir(parents=True, exist_ok=True)
            np.savez(out, emb=e, idx=np.arange(len(e)), cost=json.dumps({"embed": {"seconds": 1.0}}), params_m=385.0)
    HD.HEAD.update(max_epochs=2, batch=512)
    HD.train_heads(paths, "moment256", "cpu")
    HD.score_heads(paths, "moment256", "val", "cpu")
    for exp, model, seed in (("E1", "moment256_mlp", 0), ("E3", "moment256_mlp", 2), ("E2", "moment256_ridge", 0)):
        assert C.done(paths, exp, model, seed, "val")


def test_claims_signs_and_report(paths, monkeypatch):
    d = C.load(paths, "A", "val")
    preds = {"lstm": np.full_like(d["y"], 20.0), "chronos2_ft": d["y"] * 0.9, "chronos2_zs": np.zeros_like(d["y"])}
    for model, pred in preds.items():
        for exp in ("E1", "E2"):
            C.write_metrics(paths, exp, model, 0, "val", "A" if exp == "E1" else "B", pred, d,
                            {"coverage_80": [0.8] * 5})
    runs = EF.fm_runs(paths, "val")
    runs[("E1", "baseline")] = [{**runs[("E1", "chronos2_zs")][0], "model": "baseline"}]
    cl = EF.claims(runs)
    assert cl["chronos2_ft_beats_lstm_A"]["allowed"] is True
    assert cl["chronos2_ft_beats_baseline_A"]["allowed"] is True
    assert cl["chronos2_zs_beats_baseline_A"]["skill"] == pytest.approx(0.0, abs=1e-9)
    assert cl["ft_beats_zs_A"]["allowed"] is True
    assert cl["chronos2_ft_coverage_ok_A"]["allowed"] is True
    for f in (paths.metrics / "fm").glob("E*_lstm_*"):
        f.unlink()  # the original LSTM lives outside fm/: the report reads it from metrics/
    res = EF.run(paths, "val", ensemble=False)
    assert "E1_chronos2_ft" in res["table"]
    assert (paths.figures / "fm" / "fig_fm_coverage_val.png").exists()
    assert (paths.metrics / "fm" / "summary_fm_val.md").exists()
