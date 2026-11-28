"""The config-driven runner writes a complete results folder and guards the test split."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from resolve.clients import EndpointConfig, FakeAgent, FakeUser, ScriptedToolCall, ScriptedTurn
from resolve.config import ConfigError
from resolve.rollout import load_trajectories
from resolve.run import EvalConfig, SplitNotAllowedError, load_eval_config, run

GOLD = ScriptedToolCall(
    name="create_task", arguments={"user_id": "user_1", "title": "Important Meeting"}
)


def config(**overrides: Any) -> EvalConfig:
    endpoint = EndpointConfig(model="fake", base_url="http://unused/v1")
    base: dict[str, Any] = dict(
        name="mock-smoke",
        domains=["mock"],
        split="all",
        task_ids=["create_task_1"],
        trials=2,
        seed=10,
        agent=endpoint,
        user=endpoint,
        concurrency=2,
        ks=[1, 2],
    )
    return EvalConfig(**{**base, **overrides})


def make_factories() -> tuple[Any, Any]:
    def agent_factory(_: EndpointConfig):  # type: ignore[no-untyped-def]
        def build(env):  # type: ignore[no-untyped-def]
            turns = [ScriptedTurn(tool_calls=(GOLD,)), ScriptedTurn(content="Done.")]
            return FakeAgent(turns, tools=env.get_tools())

        return build

    def user_factory(_: EndpointConfig):  # type: ignore[no-untyped-def]
        def build(env, task):  # type: ignore[no-untyped-def]
            return FakeUser(["Create 'Important Meeting' for user_1.", "###STOP###"])

        return build

    return agent_factory, user_factory


def test_runner_writes_complete_results(tmp_path: Path) -> None:
    agent_factory, user_factory = make_factories()
    metrics = run(config(), tmp_path, agent_factory=agent_factory, user_factory=user_factory)

    for name in (
        "trajectories.jsonl.gz",
        "results.jsonl",
        "metrics.json",
        "metrics.md",
        "errors.json",
        "config.yaml",
        "run_info.json",
    ):
        assert (tmp_path / name).is_file(), name
    assert len(load_trajectories(tmp_path / "trajectories.jsonl.gz")) == 2
    assert metrics["mock"].pass_hat[1].value == 1.0
    assert metrics["mock"].pass_hat[2].value == 1.0
    info = json.loads((tmp_path / "run_info.json").read_text())
    assert info["conversations"] == 2 and info["runner_errors"] == 0
    assert "pass^1" in (tmp_path / "metrics.md").read_text()


def test_crashes_count_as_failures(tmp_path: Path) -> None:
    def broken_agent(_: EndpointConfig):  # type: ignore[no-untyped-def]
        def build(env):  # type: ignore[no-untyped-def]
            raise ConnectionError("agent server down")

        return build

    _, user_factory = make_factories()
    metrics = run(config(), tmp_path, agent_factory=broken_agent, user_factory=user_factory)
    assert metrics["mock"].pass_hat[1].value == 0.0
    errors = json.loads((tmp_path / "errors.json").read_text())
    assert len(errors) == 2 and "agent server down" in errors[0]["error"]


def test_test_split_needs_explicit_permission(tmp_path: Path) -> None:
    with pytest.raises(SplitNotAllowedError):
        run(config(domains=["retail"], split="test"), tmp_path)


def test_protocol_fills_fixed_conditions_and_cannot_be_overridden(tmp_path: Path) -> None:
    cfg = load_eval_config("configs/eval/m2_smoke.yaml")
    assert cfg.user.model == "user-simulator" and cfg.user.temperature == 0.0
    assert cfg.seed == 1000 and cfg.rollout.max_steps == 200
    assert cfg.protocol == "configs/eval/protocol.yaml"
    assert cfg.trials == 1  # smoke runs may shrink trials, never change the simulator

    sneaky = tmp_path / "sneaky.yaml"
    sneaky.write_text(
        "name: x\ndomains: [mock]\nsplit: all\nseed: 1\n"
        "agent: {model: a, base_url: 'http://x/v1'}\n"
    )
    with pytest.raises(ConfigError, match="only the protocol may set"):
        load_eval_config(sneaky)


def test_protocol_sets_request_timing_for_agent_and_simulator(tmp_path: Path) -> None:
    cfg = load_eval_config("configs/eval/m2_dev_8b.yaml")
    assert cfg.agent.timeout_s == cfg.user.timeout_s == 600
    assert cfg.agent.num_retries == cfg.user.num_retries == 1

    sneaky = tmp_path / "sneaky.yaml"
    sneaky.write_text(
        "name: x\ndomains: [mock]\nsplit: all\n"
        "agent: {model: a, base_url: 'http://x/v1', timeout_s: 5}\n"
    )
    with pytest.raises(ConfigError, match="only the protocol may set"):
        load_eval_config(sneaky)


def test_protocol_defaults_match_eval_plan() -> None:
    cfg = load_eval_config("configs/eval/m2_smoke.yaml")
    from resolve.config import load_config
    from resolve.run import Protocol

    protocol = load_config("configs/eval/protocol.yaml", Protocol)
    assert protocol.trials == 4 and protocol.ks == [1, 4]
    assert cfg.rewards == protocol.rewards
