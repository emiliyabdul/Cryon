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
