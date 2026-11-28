"""The dev pool is fixed, reproducible, disjoint from fit, and never touches the test split."""

from __future__ import annotations

import json

import pytest

from resolve.paths import DATA_DIR
from resolve.splits import DevPool, carve, load_dev_pool

REAL_DATA = DATA_DIR / "tau2" / "tau2" / "domains"


def test_carve_is_reproducible_and_disjoint() -> None:
    ids = {"retail": [str(i) for i in range(74)], "airline": [str(i) for i in range(30)]}
    a = carve(ids, {"retail": 20, "airline": 10}, seed=7)
    b = carve(ids, {"retail": 20, "airline": 10}, seed=7)
    c = carve(ids, {"retail": 20, "airline": 10}, seed=8)
    assert a == b and a != c
    assert len(a.dev["retail"]) == 20 and len(a.fit["retail"]) == 54
    assert not set(a.dev["airline"]) & set(a.fit["airline"])


def test_stratified_carve_keeps_label_shares() -> None:
    ids = {"airline": [str(i) for i in range(30)]}
    labels = {"airline": {str(i): "no-action" if i < 16 else "action" for i in range(30)}}
    pool = carve(ids, {"airline": 10}, seed=3, strata=labels)
    no_action = sum(labels["airline"][i] == "no-action" for i in pool.dev["airline"])
    assert no_action == 5  # 16/30 of 10 = 5.33 -> 5, and 14/30 of 10 = 4.67 -> 5


def test_carve_rejects_impossible_sizes() -> None:
    with pytest.raises(ValueError):
        carve({"airline": ["1", "2"]}, {"airline": 2}, seed=0)


def test_overlapping_pool_is_invalid() -> None:
    with pytest.raises(ValueError, match="overlap"):
        DevPool(seed=0, tau2_commit="x", dev={"retail": ["1"]}, fit={"retail": ["1", "2"]})


def test_committed_dev_pool_matches_plan() -> None:
    pool = load_dev_pool()
    assert {d: len(v) for d, v in pool.dev.items()} == {"airline": 10, "retail": 20}
    assert {d: len(v) for d, v in pool.fit.items()} == {"airline": 20, "retail": 54}


@pytest.mark.skipif(not REAL_DATA.exists(), reason="needs `python -m resolve.tau2_data`")
def test_dev_pool_is_inside_train_and_outside_test() -> None:
    pool = load_dev_pool()
    for domain in ("retail", "airline"):
        splits = json.loads((REAL_DATA / domain / "split_tasks.json").read_text())
        assert set(pool.dev[domain]) | set(pool.fit[domain]) == set(splits["train"])
        assert not (set(pool.dev[domain]) | set(pool.fit[domain])) & set(splits["test"])
