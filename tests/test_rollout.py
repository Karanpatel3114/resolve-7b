"""A scripted conversation runs through tau2's orchestrator and survives save/load."""

from __future__ import annotations

from pathlib import Path

from tau2.registry import registry

from resolve.clients import FakeAgent, FakeUser, ScriptedToolCall, ScriptedTurn
from resolve.rollout import (
    RolloutSettings,
    Trajectory,
    load_trajectories,
    run_episode,
    save_trajectories,
)

CREATE_TASK = ScriptedToolCall(
    name="create_task", arguments={"user_id": "user_1", "title": "Important Meeting"}
)


def mock_task(task_id: str = "create_task_1"):  # type: ignore[no-untyped-def]
    return next(t for t in registry.get_tasks_loader("mock")() if t.id == task_id)


def run_scripted(turns: list[ScriptedTurn], lines: list[str], **kwargs: object) -> Trajectory:
    return run_episode(
        "mock",
        mock_task(),
        lambda env: FakeAgent(turns, tools=env.get_tools()),
        lambda env, task: FakeUser(lines),
        seed=7,
        agent_model="fake-agent",
        user_model="fake-user",
        **kwargs,  # type: ignore[arg-type]
    )


def test_scripted_conversation_runs_to_user_stop() -> None:
    trajectory = run_scripted(
        [ScriptedTurn(tool_calls=(CREATE_TASK,)), ScriptedTurn(content="Created it for you.")],
        ["Please create a task called 'Important Meeting' for user_1.", "Thanks! ###STOP###"],
    )
    assert trajectory.termination_reason == "user_stop"
    sim = trajectory.simulation_run()
    roles = [m.role for m in sim.messages]
    assert roles == ["assistant", "user", "assistant", "tool", "assistant", "user"]
    tool_message = sim.messages[3]
    assert "Important Meeting" in tool_message.content
    assert not tool_message.error


def test_max_steps_ends_a_runaway_conversation() -> None:
    chatty = [ScriptedTurn(content=f"Still checking ({i})...") for i in range(20)]
    lines = [f"Any news? ({i})" for i in range(20)]
    trajectory = run_scripted(chatty, lines, settings=RolloutSettings(max_steps=6))
    assert trajectory.termination_reason == "max_steps"


def test_trajectories_round_trip_through_gzip_jsonl(tmp_path: Path) -> None:
    trajectory = run_scripted(
        [ScriptedTurn(tool_calls=(CREATE_TASK,)), ScriptedTurn(content="Done.")],
        ["Create 'Important Meeting' for user_1.", "###STOP###"],
    )
    path = tmp_path / "run" / "trajectories.jsonl.gz"
    assert save_trajectories(path, [trajectory, trajectory]) == 2
    loaded = load_trajectories(path)
    assert loaded == [trajectory, trajectory]
    assert loaded[0].simulation_run().task_id == "create_task_1"
