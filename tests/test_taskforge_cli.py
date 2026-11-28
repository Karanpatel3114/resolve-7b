"""Task pools are reproducible, carry a manifest, and run through the evaluation runner."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import resolve.run as runner
from resolve.clients import EndpointConfig, FakeAgent, FakeUser, ScriptedToolCall, ScriptedTurn
from resolve.run import EvalConfig, run
from resolve.taskforge.pool import TaskforgeConfig, load_pool, write_pool

CONFIG = TaskforgeConfig(near_duplicate_threshold=0.5, max_attempts_per_task=20)


def test_pool_is_deterministic_and_has_a_manifest(tmp_path: Path) -> None:
    a = write_pool("retail", 5, 7, tmp_path / "a.jsonl", CONFIG)
    b = write_pool("retail", 5, 7, tmp_path / "b.jsonl", CONFIG)
    assert a["sha256"] == b["sha256"] and a["generated"] == 5
    manifest = json.loads((tmp_path / "a.jsonl.manifest.json").read_text())
    assert manifest["generator_version"] and manifest["seed"] == 7 and "stats" in manifest
    assert len(load_pool(tmp_path / "a.jsonl")) == 5


def test_runner_evaluates_a_pool_with_gold_replays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_pool("retail", 3, 1, tmp_path / "pool.jsonl", CONFIG)
    gold = {t.id: t.evaluation_criteria.actions for t in load_pool(tmp_path / "pool.jsonl")}
    current: dict[str, str] = {}

    def agent_factory(_: EndpointConfig):  # type: ignore[no-untyped-def]
        def build(env):  # type: ignore[no-untyped-def]
            turns = [ScriptedTurn(tool_calls=(ScriptedToolCall(name=a.name, arguments=a.arguments),))
                     for a in gold[current["id"]]] + [ScriptedTurn(content="Done.")]  # fmt: skip
            return FakeAgent(turns, tools=env.get_tools())

        return build

    def user_factory(_: EndpointConfig):  # type: ignore[no-untyped-def]
        def build(env, task):  # type: ignore[no-untyped-def]
            return FakeUser(["Hi", "###STOP###"])

        return build

    endpoint = EndpointConfig(model="fake", base_url="http://unused/v1")
    cfg = EvalConfig(name="pool", domains=["retail"], split=f"pool:{tmp_path / 'pool.jsonl'}",
                     trials=1, seed=0, agent=endpoint, user=endpoint, concurrency=1, ks=[1])  # fmt: skip

    original = runner.run_episode

    def tracking(domain, task, *args, **kwargs):  # type: ignore[no-untyped-def]
        current["id"] = task.id
        return original(domain, task, *args, **kwargs)

    monkeypatch.setattr(runner, "run_episode", tracking)
    metrics = run(cfg, tmp_path / "out", agent_factory=agent_factory, user_factory=user_factory)
    assert metrics["retail"].n_tasks == 3 and metrics["retail"].pass_hat[1].value == 1.0
