import numpy as np

from cryon import baselines as B
from cryon import robustness as R


def test_ses_alpha_one_is_persistence(windows):
    rel = B._rel(windows["test"]["X"], float(windows["test"]["scale"]))
    assert np.allclose(B.ses(rel, 1.0), B.persistence(rel))


def test_default_params_unchanged(windows):
    tr, va, te = windows["train"], windows["val"], windows["test"]
    a, b = B.run_baselines(tr, va, te), B.run_baselines(tr, va, te, params=B.PARAMS)
    assert a["_best"] == b["_best"]
    for f in B.PARAMS:
        assert a[f]["param"] == b[f]["param"]
        assert np.allclose(a[f]["preds"]["test"], b[f]["preds"]["test"])


def test_unit_weights_give_pooled_mae(windows):
    te = windows["test"]
    pred = B.mean_last(B._rel(te["X"], float(te["scale"])), 12)
    a, c, origins, blocks = R.cell_sums(pred, te)
    m = te["y_mask"][:, :3]
    pooled = (np.abs(pred - te["y"])[:, :3] * m).sum() / m.sum()
    wd, wb = np.ones((1, len(origins))), np.ones((1, len(blocks)))
    assert np.isclose(R.mae_draws(a, c, wd, wb)[0], pooled)


def test_date_weights_sum_to_number_of_origins():
    w = R.date_weights(13, 50, np.random.default_rng(0))
    assert w.shape == (50, 13) and np.all(w.sum(1) == 13)
