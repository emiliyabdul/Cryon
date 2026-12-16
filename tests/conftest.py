import pytest

from cryon.config import data_cfg
from cryon.preprocess import preprocess
from cryon.split import make_split
from cryon.synthetic import make_area
from cryon import windows as W


@pytest.fixture(scope="session")
def cfg():
    return data_cfg()


@pytest.fixture(scope="session")
def area(cfg):
    raw = make_area("A", seed=1, grid_n=60, spacing_km=0.5, n_dates=170, lon0=45.0, lat0=40.3)
    cube, table, thr = preprocess(raw, cfg)
    split, blocks, set_id = make_split("A", cube, cfg)
    return dict(raw=raw, cube=cube, table=table, split=split, blocks=blocks, set_id=set_id)


@pytest.fixture(scope="session")
def windows(cfg, area, tmp_path_factory):
    out = tmp_path_factory.mktemp("proc")
    return W.build_area(area["cube"], area["split"], area["blocks"], area["set_id"], cfg, out)
