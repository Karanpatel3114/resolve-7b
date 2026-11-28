"""Generated tasks are validated: gold actions run, change the DB as expected, and score 1."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from resolve.taskforge.base import make_task
from resolve.taskforge.generate import InvalidTaskError, generate, replay_gold, validate
from resolve.taskforge.retail import TEMPLATES

DB = json.loads(
    (Path(__file__).parent / "fixtures/tau2_data/tau2/domains/retail/db.json").read_text()
)
AUTH = ("find_user_id_by_email", {"email": "ada.lane@example.com"})


def task(*actions: tuple[str, dict[str, object]], task_id: str = "t"):  # type: ignore[no-untyped-def]
    return make_task(task_id, "retail", reason="r", known="k", unknown="", persona="p",
                     actions=[AUTH, *actions])  # fmt: skip


def test_good_task_validates_and_gold_replay_scores_one() -> None:
    t = task(("cancel_pending_order", {"order_id": "#T1000001", "reason": "no longer needed"}))
    validate("retail", t)
    assert replay_gold("retail", t) == 1.0


def test_failing_gold_action_is_rejected() -> None:
    t = task(("cancel_pending_order", {"order_id": "#T1000002", "reason": "no longer needed"}))
    with pytest.raises(InvalidTaskError, match="failed"):  # #T1000002 is delivered, not pending
        validate("retail", t)


def test_read_only_gold_must_leave_db_unchanged() -> None:
    validate("retail", task(("get_order_details", {"order_id": "#T1000005"})))


def test_generate_keeps_only_valid_distinct_tasks() -> None:
    tasks, stats = generate("retail", DB, TEMPLATES, n=12, seed=3)
    assert tasks and stats["invalid"] == 0
    ids = [t.task.id for t in tasks]
    assert len(ids) == len(set(ids))
    sigs = {json.dumps([(a.name, a.arguments) for a in t.task.evaluation_criteria.actions], sort_keys=True)
            for t in tasks}  # fmt: skip
    assert len(sigs) == len(tasks)
    assert sum(v for k, v in stats.items() if k.startswith("kept:")) == len(tasks)
