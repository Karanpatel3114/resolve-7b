"""End to end on tau2's mock domain: run, save, reload, score, summarize, aggregate.

A scripted agent plays several tasks for 4 trials each, failing on purpose in
known trials, so the final pass^1 / pass^4 / violation numbers are known in
advance. Everything runs offline with fakes.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from resolve.clients import FakeAgent, FakeUser, ScriptedToolCall, ScriptedTurn
from resolve.config import load_config
from resolve.evaluate import aggregate, summarize_episode
from resolve.rewards import RewardConfig, find_task, score
from resolve.rollout import Trajectory, load_trajectories, run_episode, save_trajectories

TRIALS = 4


def tool(name: str, **arguments: object) -> ScriptedTurn:
    return ScriptedTurn(tool_calls=(ScriptedToolCall(name=name, arguments=dict(arguments)),))


DONE = ScriptedTurn(content="All done.")
SCRIPTS = {
    # task id -> (correct turns, wrong turns, user lines)
    "create_task_1": (
        [tool("create_task", user_id="user_1", title="Important Meeting"), DONE],
        [tool("create_task", user_id="user_1", title="Meeting"), DONE],
        ["Create a task 'Important Meeting' for user_1.", "Thanks ###STOP###"],
    ),
    "update_task_1": (
        [tool("update_task_status", task_id="task_1", status="completed"), DONE],
        [ScriptedTurn(content="Sorry, I can't change task status."), DONE],
        ["Please mark task_1 as completed.", "Thanks ###STOP###"],
    ),
}
# (task, trial) pairs where the agent follows the wrong script.
FAILURES = {("create_task_1", 2), ("update_task_1", 0), ("update_task_1", 3)}


def play(task_id: str, trial: int) -> Trajectory:
    correct, wrong, lines = SCRIPTS[task_id]
    turns = wrong if (task_id, trial) in FAILURES else correct
    return run_episode(
        "mock",
        find_task("mock", task_id),
        lambda env: FakeAgent(turns, tools=env.get_tools()),
        lambda env, task: FakeUser(lines),
        seed=1000 + trial,
        trial=trial,
        agent_model="fake-agent",
        user_model="fake-user",
    )


@pytest.fixture(scope="module")
def saved_run(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("run") / "trajectories.jsonl.gz"
    save_trajectories(path, (play(t, i) for t in SCRIPTS for i in range(TRIALS)))
    return path


def test_full_pipeline_produces_expected_metrics(saved_run: Path) -> None:
    config = load_config("configs/rewards/default.yaml", RewardConfig)
    trajectories = load_trajectories(saved_run)
    assert len(trajectories) == len(SCRIPTS) * TRIALS

    summaries = []
    for traj in trajectories:
        task = find_task(traj.domain, traj.task_id)
        result = score(traj, config, task)
        expected = (traj.task_id, traj.trial) not in FAILURES
        assert result.success is expected, (traj.task_id, traj.trial)
        assert result.excluded_basis == []  # these mock tasks have no LLM-judged parts
        summaries.append(summarize_episode(traj, result, task))

    metrics = aggregate(summaries, ks=(1, 4), n_resamples=1000)["mock"]
    assert (metrics.n_tasks, metrics.trials_per_task) == (2, TRIALS)
    assert metrics.pass_hat[1].value == pytest.approx((3 / 4 + 2 / 4) / 2)
    assert metrics.pass_hat[4].value == 0.0  # neither task is solved on all 4 trials
    # wrong create = forbidden write; refused update = wrongful refusal
    assert metrics.policy_violation_rate.value == pytest.approx(3 / 8)
    assert metrics.invalid_call_rate.value == 0.0
    ci = metrics.pass_hat[1]
    assert 0.0 <= ci.low <= ci.value <= ci.high <= 1.0


def test_rescoring_a_saved_run_is_deterministic(saved_run: Path) -> None:
    config = load_config("configs/rewards/default.yaml", RewardConfig)
    first = [score(t, config) for t in load_trajectories(saved_run)]
    second = [score(t, config) for t in load_trajectories(saved_run)]
    assert first == second


def test_same_script_and_seed_give_the_same_conversation() -> None:
    a, b = play("update_task_1", 1), play("update_task_1", 1)
    content = lambda t: [(m.role, m.content) for m in t.simulation_run().messages]  # noqa: E731
    assert content(a) == content(b)
