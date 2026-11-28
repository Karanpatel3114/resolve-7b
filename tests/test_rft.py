"""Rejection sampling keeps only verified successes, from the agent's view, never dev/test tasks."""

from __future__ import annotations

from pathlib import Path

import pytest
from tau2.registry import registry

from resolve.clients import FakeAgent, FakeUser, ScriptedToolCall, ScriptedTurn
from resolve.rft import collect
from resolve.rollout import run_episode, save_trajectories
from resolve.taskforge.pool import TaskforgeConfig, load_pool, write_pool

CONFIG = TaskforgeConfig(near_duplicate_threshold=0.5, max_attempts_per_task=20)


def attempt(task, trial: int, correct: bool):  # type: ignore[no-untyped-def]
    actions = task.evaluation_criteria.actions if correct else task.evaluation_criteria.actions[:1]
    turns = [
        ScriptedTurn(tool_calls=(ScriptedToolCall(name=a.name, arguments=a.arguments),))
        for a in actions
    ]
    turns.append(ScriptedTurn(content="Done."))
    return run_episode("retail", task, lambda env: FakeAgent(turns, tools=env.get_tools()),
                       lambda env, t: FakeUser(["Hi", "###STOP###"]), seed=trial, trial=trial,
                       agent_model="sft", user_model="sim")  # fmt: skip


def test_collect_keeps_verified_successes_only(tmp_path: Path) -> None:
    write_pool("retail", 4, 4, tmp_path / "pool.jsonl", CONFIG)
    tasks = load_pool(tmp_path / "pool.jsonl")
    reads = ("get_", "find_")
    writes = [t for t in tasks if not t.evaluation_criteria.actions[-1].name.startswith(reads)]
    trajs = [attempt(t, k, correct=(k != 1)) for t in writes for k in range(3)]  # trial 1 fails
    save_trajectories(tmp_path / "trajectories.jsonl.gz", trajs)

    examples, summary = collect(
        [tmp_path / "trajectories.jsonl.gz"], [tmp_path / "pool.jsonl"], max_per_task=1
    )

    assert summary["synthetic"]["attempts"] == 3 * len(writes)
    assert summary["synthetic"]["successes"] == 2 * len(writes)
    assert len(examples) == len(writes) == summary["tasks_with_a_success"]  # capped at 1 per task
    ex = examples[0]
    assert ex.source == "tau2" and "<policy>" in ex.messages[0]["content"]
    assert {t["function"]["name"] for t in ex.tools} >= {
        "cancel_pending_order",
        "get_order_details",
    }


def test_dev_or_test_tasks_are_refused(tmp_path: Path) -> None:
    test_task = next(t for t in registry.get_tasks_loader("retail")() if t.id == "fx-test-1")
    save_trajectories(tmp_path / "trajectories.jsonl.gz", [attempt(test_task, 0, correct=True)])
    with pytest.raises(ValueError, match="dev or test"):
        collect([tmp_path / "trajectories.jsonl.gz"], [], max_per_task=2)
