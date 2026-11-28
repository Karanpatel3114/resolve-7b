"""The leakage guard rejects test-split entities and near-duplicate wording."""

from __future__ import annotations

import json
from pathlib import Path

from resolve.taskforge.base import SynthTask, make_task
from resolve.taskforge.dedupe import LeakageGuard, jaccard, task_entities, trigrams
from resolve.taskforge.generate import generate
from resolve.taskforge.retail import TEMPLATES


def synth(reason: str, ids: set[str]) -> SynthTask:
    task = make_task("s", "retail", reason=reason, known="", unknown="", persona="",
                     actions=[("get_order_details", {"order_id": "#T1000001"})])  # fmt: skip
    return SynthTask(template="x", task=task, entity_ids=frozenset(ids))


TEST_TEXT = "You want to return the water bottle from your order and get a refund to your paypal account today"


def test_touching_a_test_entity_is_rejected() -> None:
    guard = LeakageGuard({"#W1234567", "ada_lane_1001"}, [TEST_TEXT], threshold=0.5)
    assert guard.check(synth("Cancel my order please.", {"ada_lane_1001", "#T1"})) == "test_entity"
    assert guard.check(synth("Cancel my order please.", {"ben_cole_1002"})) is None


def test_near_duplicate_wording_is_rejected() -> None:
    guard = LeakageGuard(set(), [TEST_TEXT], threshold=0.5)
    copied = TEST_TEXT.replace("today", "now")
    assert guard.check(synth(copied, set())) == "near_duplicate"
    assert guard.check(synth("I moved; please update my default address.", set())) is None


def test_entities_come_from_actions_text_and_name_zip_lookups() -> None:
    task = make_task(
        "t", "retail",
        reason="You want to cancel order #W7654321.", known="", unknown="", persona="",
        actions=[("find_user_id_by_name_zip", {"first_name": "Ada", "last_name": "Lane", "zip": "62701"}),
                 ("get_item_details", {"item_id": "2000000001"})],
    )  # fmt: skip
    found = task_entities(task, {("Ada", "Lane", "62701"): "ada_lane_1001"})
    assert {"#W7654321", "ada_lane_1001", "2000000001"} <= found


def test_jaccard_basics() -> None:
    assert jaccard(trigrams("a b c d"), trigrams("a b c d")) == 1.0
    assert jaccard(trigrams("a b c"), trigrams("x y z")) == 0.0


def test_generate_counts_leaks() -> None:
    db = json.loads(
        (Path(__file__).parent / "fixtures/tau2_data/tau2/domains/retail/db.json").read_text()
    )
    guard = LeakageGuard({"ada_lane_1001"}, [], threshold=0.5)  # pretend Ada is a test user
    tasks, stats = generate("retail", db, TEMPLATES, n=6, seed=1, guard=guard)
    assert stats["leak:test_entity"] > 0
    assert all("ada_lane_1001" not in t.entity_ids for t in tasks)
