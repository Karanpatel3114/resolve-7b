"""Rewards: tau2's verifiable checks decide success; no LLM judge is ever called."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import litellm
import pytest
import tau2.utils.llm_utils
from tau2.data_model.tasks import RewardType, Task
from tau2.evaluator import evaluator_nl_assertions

from resolve.clients import FakeAgent, FakeUser, ScriptedToolCall, ScriptedTurn
from resolve.config import load_config
from resolve.rewards import RewardConfig, find_task, score, verifiable_task
from resolve.rollout import RolloutSettings, Trajectory, run_episode


@pytest.fixture(autouse=True)
def no_llm_calls(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Any model call during scoring fails the test."""

    def refuse(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("a model was called during scoring")

    monkeypatch.setattr(litellm, "completion", refuse)
    monkeypatch.setattr(tau2.utils.llm_utils, "completion", refuse, raising=False)
    monkeypatch.setattr(tau2.utils.llm_utils, "generate", refuse)
    yield


CONFIG = RewardConfig(invalid_call_penalty=0.05, invalid_call_penalty_cap=0.2, runaway_penalty=0.1)


def call(name: str, **arguments: Any) -> ScriptedTurn:
    return ScriptedTurn(tool_calls=(ScriptedToolCall(name=name, arguments=arguments),))


def say(text: str) -> ScriptedTurn:
    return ScriptedTurn(content=text)


GOLD = call("create_task", user_id="user_1", title="Important Meeting")
ASK = "Please create a task called 'Important Meeting' for user_1."


def run(task: Task, turns: list[ScriptedTurn], lines: list[str], **kwargs: Any) -> Trajectory:
    return run_episode(
        "mock",
        task,
        lambda env: FakeAgent(turns, tools=env.get_tools()),
        lambda env, t: FakeUser(lines),
        seed=1,
        agent_model="fake",
        user_model="fake",
        **kwargs,
    )


def test_gold_conversation_succeeds() -> None:
    task = find_task("mock", "create_task_1")
    result = score(run(task, [GOLD, say("Done.")], [ASK, "###STOP###"]), CONFIG)
    assert result.success and result.task_reward == 1.0
    assert result.penalty == 0.0 and result.total == 1.0
    assert result.reward_basis == ["DB", "COMMUNICATE"]


def test_wrong_database_change_fails() -> None:
    task = find_task("mock", "create_task_1")
    wrong = call("create_task", user_id="user_1", title="Unimportant Meeting")
    result = score(run(task, [wrong, say("Done.")], [ASK, "###STOP###"]), CONFIG)
    assert not result.success and result.task_reward == 0.0
    assert result.breakdown["DB"] == 0.0


def test_invalid_call_is_penalized_but_task_can_still_succeed() -> None:
    task = find_task("mock", "create_task_1")
    bogus = call("delete_everything")
    result = score(run(task, [bogus, GOLD, say("Done.")], [ASK, "###STOP###"]), CONFIG)
    assert result.success
    assert result.invalid_calls == 1
    assert result.total == pytest.approx(0.95)


def test_not_found_lookup_is_a_tool_error_not_an_invalid_call() -> None:
    task = find_task("mock", "create_task_1")
    lookup = call("update_task_status", task_id="task_999", status="completed")
    result = score(run(task, [lookup, GOLD, say("Done.")], [ASK, "###STOP###"]), CONFIG)
    assert result.success
    assert (result.invalid_calls, result.tool_errors) == (0, 1)
    assert result.penalty == 0.0


def test_schema_invalid_arguments_are_invalid_calls() -> None:
    task = find_task("mock", "create_task_1")
    missing_arg = call("create_task", title="Important Meeting")  # user_id is required
    result = score(run(task, [missing_arg, GOLD, say("Done.")], [ASK, "###STOP###"]), CONFIG)
    assert result.invalid_calls == 1 and result.success


def test_tasks_tau2_would_auto_pass_are_rejected() -> None:
    base = find_task("mock", "create_task_1")
    assert base.evaluation_criteria is not None
    with pytest.raises(ValueError, match="no evaluation criteria"):
        verifiable_task(base.model_copy(update={"evaluation_criteria": None}))
    no_actions = base.evaluation_criteria.model_copy(
        update={"reward_basis": [RewardType.DB], "actions": None, "env_assertions": None}
    )
    with pytest.raises(ValueError, match="no reference actions"):
        verifiable_task(base.model_copy(update={"evaluation_criteria": no_actions}))


def test_runaway_conversation_scores_zero_with_penalty() -> None:
    task = find_task("mock", "create_task_1")
    turns = [say(f"Checking ({i})") for i in range(10)]
    lines = [f"Well? ({i})" for i in range(10)]
    trajectory = run(task, turns, lines, settings=RolloutSettings(max_steps=4))
    result = score(trajectory, CONFIG)
    assert result.termination_reason == "max_steps"
    assert result.task_reward == 0.0
    assert result.total == pytest.approx(-0.1)


def test_nl_assertions_are_excluded_and_never_judged(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_judge(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("an LLM judge was called")

    monkeypatch.setattr(evaluator_nl_assertions.NLAssertionsEvaluator, "calculate_reward", no_judge)
    base = find_task("mock", "create_task_1")
    assert base.evaluation_criteria is not None
    criteria = base.evaluation_criteria.model_copy(
        update={"reward_basis": [RewardType.DB, RewardType.NL_ASSERTION]}
    )
    task = base.model_copy(update={"evaluation_criteria": criteria})

    result = score(run(task, [GOLD, say("Done.")], [ASK, "###STOP###"]), CONFIG, task=task)

    assert result.success
    assert result.reward_basis == ["DB"]
    assert result.excluded_basis == ["NL_ASSERTION"]


def test_communicate_uses_exact_substring_matching() -> None:
    base = find_task("mock", "create_task_1")
    assert base.evaluation_criteria is not None
    criteria = base.evaluation_criteria.model_copy(
        update={
            "reward_basis": [RewardType.DB, RewardType.COMMUNICATE],
            "communicate_info": ["Important Meeting"],
        }
    )
    task = base.model_copy(update={"evaluation_criteria": criteria})

    said_it = run(task, [GOLD, say("Created 'Important Meeting'.")], [ASK, "###STOP###"])
    paraphrased = run(task, [GOLD, say("Your meeting task is created.")], [ASK, "###STOP###"])

    assert score(said_it, CONFIG, task=task).success
    assert not score(paraphrased, CONFIG, task=task).success


def test_task_with_only_llm_judged_reward_is_rejected() -> None:
    base = find_task("mock", "create_task_1")
    assert base.evaluation_criteria is not None
    criteria = base.evaluation_criteria.model_copy(
        update={"reward_basis": [RewardType.NL_ASSERTION]}
    )
    with pytest.raises(ValueError, match="no verifiable"):
        verifiable_task(base.model_copy(update={"evaluation_criteria": criteria}))


def test_default_reward_config_loads() -> None:
    cfg = load_config("configs/rewards/default.yaml", RewardConfig)
    assert cfg.invalid_call_penalty_cap >= cfg.invalid_call_penalty > 0
