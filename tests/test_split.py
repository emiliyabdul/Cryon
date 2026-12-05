import numpy as np


def test_no_block_in_two_sets(area, windows):
    seen = {}
    for name, d in windows.items():
        for b in np.unique(d["block_id"]):
            assert seen.setdefault(int(b), name) == name


def test_no_pixel_in_two_sets(windows):
    sets = [set(d["pixel_id"].tolist()) for d in windows.values()]
    assert not (sets[0] & sets[1]) and not (sets[0] & sets[2]) and not (sets[1] & sets[2])


def test_buffer_respected(area, cfg):
    cube, set_id = area["cube"], area["set_id"]
    xy = np.column_stack([cube.x_km, cube.y_km])
    kept = np.flatnonzero(set_id >= 0)
    from scipy.spatial import cKDTree
    tree = cKDTree(xy[kept])
    for i, j in tree.query_pairs(cfg["split"]["buffer_km"] * 0.999):
        assert set_id[kept[i]] == set_id[kept[j]]


def test_every_set_has_blocks(area):
    assert set(area["split"].block_set.values()) == {0, 1, 2}


def test_split_is_deterministic(area, cfg):
    from cryon.split import make_split
    s2, _, _ = make_split("A", area["cube"], cfg)
    assert s2.block_set == area["split"].block_set
