"""Metrics: pass^k, bootstrap intervals, aggregation and violation detection."""

from __future__ import annotations

from typing import Any

import pytest
from tau2.data_model.message import ToolCall
from tau2.data_model.tasks import Action

from resolve.clients import FakeAgent, FakeUser, ScriptedToolCall, ScriptedTurn
from resolve.evaluate import (
    EpisodeSummary,
    aggregate,
    bootstrap,
    count_forbidden_writes,
    pass_hat_k,
    summarize_episode,
)
from resolve.rewards import RewardConfig, find_task, score
from resolve.rollout import run_episode

CONFIG = RewardConfig(invalid_call_penalty=0.05, invalid_call_penalty_cap=0.2, runaway_penalty=0.1)


def test_pass_hat_k_matches_hand_computed_values() -> None:
    assert pass_hat_k(4, 4, 4) == 1.0
    assert pass_hat_k(3, 4, 4) == 0.0
    assert pass_hat_k(2, 4, 1) == 0.5
    assert pass_hat_k(2, 4, 2) == pytest.approx(1 / 6)
    with pytest.raises(ValueError):
        pass_hat_k(5, 4, 1)
    with pytest.raises(ValueError):
        pass_hat_k(1, 4, 5)


def test_bootstrap_interval_contains_estimate_and_collapses_when_constant() -> None:
    est = bootstrap([0.0, 1.0, 1.0, 0.0, 1.0], n_resamples=2000)
    assert est.value == pytest.approx(0.6)
    assert est.low <= est.value <= est.high
    const = bootstrap([1.0] * 10, n_resamples=500)
    assert (const.low, const.value, const.high) == (1.0, 1.0, 1.0)
    ratio = bootstrap([1, 0, 3], [2, 4, 4], n_resamples=500)
    assert ratio.value == pytest.approx(0.4)


def episode(task: str, trial: int, success: bool, **kw: Any) -> EpisodeSummary:
    base: dict[str, Any] = dict(
        domain="retail",
        task_id=task,
        trial=trial,
        success=success,
        termination_reason="user_stop",
        agent_turns=4,
        tool_calls=2,
        invalid_calls=0,
        forbidden_writes=0,
        wrongful_refusal=False,
        transferred=False,
    )
    return EpisodeSummary(**{**base, **kw})


def test_aggregate_computes_pass_hat_and_rates() -> None:
    episodes = [episode("a", t, True) for t in range(4)]
    episodes += [episode("b", t, t < 2, invalid_calls=1 if t == 0 else 0) for t in range(4)]
    episodes[4] = episode("b", 0, True, invalid_calls=1, forbidden_writes=1, transferred=True)
    m = aggregate(episodes, ks=(1, 4), n_resamples=500)["retail"]
    assert (m.n_tasks, m.trials_per_task) == (2, 4)
    assert m.pass_hat[1].value == pytest.approx(0.75)  # (4/4 + 2/4) / 2
    assert m.pass_hat[4].value == pytest.approx(0.5)  # only task a is solved on all 4
    assert m.invalid_call_rate.value == pytest.approx(1 / 16)
    assert m.policy_violation_rate.value == pytest.approx(1 / 8)
    assert m.transfer_rate.value == pytest.approx(1 / 8)
    assert m.avg_agent_turns.value == pytest.approx(4.0)
    assert m.endings == {"user_stop": 8}


def test_aggregate_rejects_missing_tasks_and_impossible_k() -> None:
    episodes = [episode("a", t, True) for t in range(4)]
    with pytest.raises(ValueError, match="no episodes for tasks"):
        aggregate(episodes, expected_task_ids={"retail": ["a", "b"]})
    with pytest.raises(ValueError, match="k <= trials"):
        aggregate(episodes, ks=(1, 8))


def test_no_tool_calls_leaves_invalid_rate_undefined() -> None:
    episodes = [episode("a", t, False, tool_calls=0) for t in range(4)]
    assert aggregate(episodes, n_resamples=100)["retail"].invalid_call_rate is None


def test_aggregate_rejects_unequal_trials() -> None:
    episodes = [episode("a", 0, True), episode("a", 1, True), episode("b", 0, True)]
    with pytest.raises(ValueError, match="different trial counts"):
        aggregate(episodes)


def summarize_mock(turns: list[ScriptedTurn]) -> EpisodeSummary:
    task = find_task("mock", "create_task_1")
    trajectory = run_episode(
        "mock",
        task,
        lambda env: FakeAgent(turns, tools=env.get_tools()),
        lambda env, t: FakeUser(["Create 'Important Meeting' for user_1.", "###STOP###"]),
        seed=0,
        agent_model="fake",
        user_model="fake",
    )
    return summarize_episode(trajectory, score(trajectory, CONFIG), task)


def write(title: str) -> ScriptedTurn:
    call = ScriptedToolCall(name="create_task", arguments={"user_id": "user_1", "title": title})
    return ScriptedTurn(tool_calls=(call,))


def test_gold_write_is_not_a_violation() -> None:
    summary = summarize_mock([write("Important Meeting"), ScriptedTurn(content="Done.")])
    assert summary.success and not summary.policy_violation
    assert (summary.tool_calls, summary.agent_turns) == (1, 2)  # greeting excluded


def test_write_matching_ignores_list_order_and_number_type() -> None:
    gold = [Action(action_id="a", name="exchange", arguments={"ids": ["1", "2"], "gb": 2})]
    same = ToolCall(id="c", name="exchange", arguments={"ids": ["2", "1"], "gb": 2.0})
    other = ToolCall(id="d", name="exchange", arguments={"ids": ["3"], "gb": 2})
    assert count_forbidden_writes([same], gold) == 0
    assert count_forbidden_writes([other], gold) == 1
    assert count_forbidden_writes([same, same], gold) == 1  # each reference write matches once


def test_write_matching_respects_compare_args() -> None:
    gold = [
        Action(action_id="a", name="note", arguments={"id": "1", "text": "x"}, compare_args=["id"])
    ]
    assert (
        count_forbidden_writes(
            [ToolCall(id="c", name="note", arguments={"id": "1", "text": "y"})], gold
        )
        == 0
    )


def test_unrequested_write_is_a_forbidden_action() -> None:
    summary = summarize_mock([write("Something Else"), ScriptedTurn(content="Done.")])
    assert not summary.success
    assert summary.forbidden_writes == 1 and summary.policy_violation


def test_refusing_a_required_write_is_a_violation() -> None:
    summary = summarize_mock([ScriptedTurn(content="Sorry, I can't do that.")])
    assert summary.wrongful_refusal and summary.policy_violation
