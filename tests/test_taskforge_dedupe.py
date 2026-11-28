"""The leakage guard rejects test-split entities and near-duplicate wording."""

from __future__ import annotations

import json
from pathlib import Path

from tau2.registry import registry

from resolve.taskforge.base import SynthTask, make_task
from resolve.taskforge.dedupe import DomainIndex, LeakageGuard, build_guard, jaccard, trigrams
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


def test_index_resolves_users_behind_ids_names_and_emails() -> None:
    index = DomainIndex(registry.get_env_constructor("retail")().tools.db)
    by_order = make_task(
        "t1",
        "retail",
        reason="Cancel order #T1000004.",
        known="",
        unknown="",
        persona="",
        actions=[],
    )
    by_name = make_task(
        "t2",
        "retail",
        reason="Help me.",
        known="You are Ada Lane in zip code 62701.",
        unknown="",
        persona="",
        actions=[],
    )
    by_email = make_task(
        "t3",
        "retail",
        reason="Help me.",
        known="Email: ben.cole@example.com",
        unknown="",
        persona="",
        actions=[("get_item_details", {"item_id": "2000000001"})],
    )
    assert index.resolve(by_order) == {"#T1000004", "ben_cole_1002"}  # order owner added
    assert index.resolve(by_name) == {"ada_lane_1001"}
    assert index.resolve(by_email) == {"ben_cole_1002"}  # catalog item ids don't count


def test_guard_from_real_shaped_test_task_excludes_name_only_user() -> None:
    """Test task fx-test-1 names Ben Cole only by name + zip and has no lookup in its gold."""
    guard = build_guard("retail", threshold=0.5)
    assert "ben_cole_1002" in guard.entities
    ben_task = make_task(
        "s",
        "retail",
        reason="Change my address.",
        known="Your email is ben.cole@example.com.",
        unknown="",
        persona="",
        actions=[("modify_user_address", {"user_id": "ben_cole_1002"})],
    )
    # even if a template forgot to declare the user, the guard finds it in the task itself
    assert (
        guard.check(SynthTask(template="x", task=ben_task, entity_ids=frozenset())) == "test_entity"
    )


def test_jaccard_basics() -> None:
    assert jaccard(trigrams("a b c d"), trigrams("a b c d")) == 1.0
    assert jaccard(trigrams("a b c"), trigrams("x y z")) == 0.0


def test_generate_counts_leaks() -> None:
    db = json.loads(
        (Path(__file__).parent / "fixtures/tau2_data/tau2/domains/retail/db.json").read_text()
    )
    index = DomainIndex(registry.get_env_constructor("retail")().tools.db)
    guard = LeakageGuard(
        {"ada_lane_1001"}, [], threshold=0.5, index=index
    )  # pretend Ada is a test user
    tasks, stats = generate("retail", db, TEMPLATES, n=6, seed=1, guard=guard)
    assert stats["leak:test_entity"] > 0
    assert all("ada_lane_1001" not in t.entity_ids for t in tasks)
