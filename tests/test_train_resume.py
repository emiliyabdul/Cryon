import numpy as np
import copy

import torch

from cryon import windows as W
from cryon.config import Paths, run_cfg
from cryon.models import build_model
from cryon.train import load_checkpoint, overfit_one_batch, train

OV = {"train": {"max_epochs": 3, "patience": 99, "batch_size": 128}}


def _setup(tmp_path, cfg, area):
    paths = Paths(tmp_path, tmp_path / "splits").ensure()
    c = copy.deepcopy(cfg)
    c["windows"]["max_pixels_per_block"] = 10
    W.build_area(area["cube"], area["split"], area["blocks"], area["set_id"], c, paths.processed)
    return paths


def test_killed_run_resumes_to_same_result(tmp_path, cfg, area):
    paths = _setup(tmp_path, cfg, area)
    a = run_cfg("e1", "cnn", 0, OV); a["name"] = "straight"
    b = run_cfg("e1", "cnn", 0, OV); b["name"] = "resumed"
    train(a, paths)
    killed = train(b, paths, stop_after_epoch=1)       # "kill" after epoch 1
    assert killed["epoch"] == 1 and not killed["finished"]
    train(b, paths)                                     # resubmit: resumes from last.pt
    ma, _ = load_checkpoint(paths.checkpoints / "straight" / "last.pt")
    mb, ckb = load_checkpoint(paths.checkpoints / "resumed" / "last.pt")
    assert ckb["epoch"] == 3 and ckb["finished"]
    for (k, va), vb in zip(ma.state_dict().items(), mb.state_dict().values()):
        assert torch.allclose(va, vb, atol=1e-6), k


def test_finished_run_is_not_retrained(tmp_path, cfg, area):
    paths = _setup(tmp_path, cfg, area)
    c = run_cfg("e1", "lstm", 0, OV)
    s1 = train(c, paths)
    s2 = train(c, paths)
    assert s1["history"] == s2["history"]


def test_overfit_one_batch(tmp_path, cfg, area):
    paths = _setup(tmp_path, cfg, area)
    assert overfit_one_batch(run_cfg("e1", "cnn", 0), paths, steps=400) < 0.05


def test_cnn_is_causal():
    m = build_model({"type": "cnn", "channels": 8, "kernel": 3, "dilations": [1, 2, 4, 8], "dropout": 0.0}).eval()
    x = torch.randn(2, 30, 2)
    y0 = m(x)
    x2 = x.clone(); x2[:, -1] += 5.0   # change only the last step
    assert not torch.allclose(y0, m(x2))
    # earlier positions must not see the last step: compare hidden state at position 10
    h = lambda inp: _hidden(m, inp)[:, :, 10]
    assert torch.allclose(h(x), h(x2))


def _hidden(m, x):
    import torch.nn.functional as F
    h = x.transpose(1, 2)
    for conv, d in zip(m.convs, m.dilations):
        h = F.gelu(conv(F.pad(h, ((m.kernel - 1) * d, 0))))
    return h


def test_model_output_shapes():
    for t in ({"type": "cnn", "channels": 64, "kernel": 3, "dilations": [1, 2, 4, 8], "dropout": 0.1},
              {"type": "lstm", "hidden": 64, "layers": 2, "dropout": 0.1}):
        assert build_model(t)(torch.randn(4, 30, 2)).shape == (4, 5)


def test_untrained_residual_model_equals_mean_baseline():
    import numpy as np
    from cryon.baselines import mean_last
    from cryon.config import load_yaml, CONFIGS
    for m in ("cnn_res", "lstm_res"):
        mc = load_yaml(CONFIGS / "models" / f"{m}.yaml")
        mc["residual_k"] = 6
        net = build_model(mc).eval()
        x = torch.randn(32, 30, 2)
        with torch.no_grad():
            out = net(x).numpy()
        np.testing.assert_allclose(out, mean_last(x[:, :, 0].numpy().astype(np.float64), 6), atol=1e-5)


def test_residual_run_trains_resumes_and_reloads(tmp_path, cfg, area):
    import json
    from cryon.evaluate import evaluate_baselines
    paths = _setup(tmp_path, cfg, area)
    paths.metrics.mkdir(parents=True, exist_ok=True)
    evaluate_baselines("A", paths)
    k = json.loads((paths.metrics / "baselines_A.json").read_text())["families"]["mean"]["param"]
    c = run_cfg("e1", "lstm_res", 0, OV)
    assert c["name"] == "E1_lstm_res_s0"
    train(c, paths, stop_after_epoch=1)
    state = train(run_cfg("e1", "lstm_res", 0, OV), paths)
    assert state["finished"]
    net, ck = load_checkpoint(paths.checkpoints / "E1_lstm_res_s0" / "best.pt")
    assert ck["cfg"]["model"]["residual_k"] == k and net.k == k


def test_spatial_run_trains_and_reloads(tmp_path, cfg, area):
    from cryon.evaluate import evaluate_baselines, evaluate_run
    paths = _setup(tmp_path, cfg, area)
    paths.metrics.mkdir(parents=True, exist_ok=True)
    evaluate_baselines("A", paths)
    state = train(run_cfg("e1", "lstm_sp", 0, OV), paths)
    assert state["finished"]
    net, ck = load_checkpoint(paths.checkpoints / "E1_lstm_sp_s0" / "best.pt")
    assert ck["cfg"]["model"]["spatial"] and net.inner.lstm.input_size == 3
    res = evaluate_run("E1", "lstm_sp", 0, "val", paths)
    assert np.isfinite(res["mae"]).all()


def test_residual_run_scores_untrained_state_and_never_ends_worse(tmp_path, cfg, area):
    import json
    from cryon.evaluate import evaluate_baselines
    paths = _setup(tmp_path, cfg, area)
    paths.metrics.mkdir(parents=True, exist_ok=True)
    evaluate_baselines("A", paths)
    c = run_cfg("e1", "cnn_res", 0, OV)
    assert c["model"]["lr"] == 1e-4
    state = train(c, paths)
    h = state["history"]
    assert h[0]["epoch"] == 0 and h[0]["train_loss"] is None
    assert state["best"] <= h[0]["val_mae_mm"] + 1e-9
    _, ck = load_checkpoint(paths.checkpoints / "E1_cnn_res_s0" / "best.pt")
    assert ck["val_mae"] == state["best"]
    base = json.loads((paths.metrics / "baselines_A.json").read_text())["families"]["mean"]["val_mae_main"]
    np.testing.assert_allclose(h[0]["val_mae_mm"], base, rtol=1e-3)   # untrained = mean baseline
