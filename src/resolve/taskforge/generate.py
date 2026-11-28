"""Generate validated synthetic tasks for a domain.

For every candidate a template emits:

1. execute its gold actions in a fresh tau2 environment; any tool error rejects it
2. the database must change if the gold has a write, and must not if it doesn't
3. replay the gold actions as a conversation and score it with ``resolve.rewards``:
   it must earn task reward 1 (the expected final state *is* the gold's outcome)
4. drop duplicates (same gold actions as an earlier task)

The result is a list of ``SynthTask`` plus counts of why candidates were rejected.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from typing import Any

from tau2.data_model.tasks import Action, Task
from tau2.environment.toolkit import ToolType, get_tool_types
from tau2.registry import registry

from resolve.clients import FakeAgent, FakeUser, ScriptedToolCall, ScriptedTurn
from resolve.rewards import RewardConfig, score
from resolve.rollout import run_episode
from resolve.taskforge.base import SynthTask, Template
from resolve.taskforge.dedupe import LeakageGuard

# Validation scores only the task reward; penalties don't matter here.
_NO_PENALTY = RewardConfig(invalid_call_penalty=0, invalid_call_penalty_cap=0, runaway_penalty=0)


class InvalidTaskError(ValueError):
    """A candidate task whose gold actions don't hold up."""


def _signature(task: Task) -> str:
    actions = task.evaluation_criteria.actions if task.evaluation_criteria else []
    return json.dumps([(a.name, a.arguments) for a in actions or []], sort_keys=True)


def replay_gold(domain: str, task: Task, actions: list[Action] | None = None) -> float:
    """Score a conversation in which the agent performs ``actions`` (default: the gold ones).

    Passing other actions grades them against ``task``'s expected final state.
    """
    if actions is None:
        actions = task.evaluation_criteria.actions if task.evaluation_criteria else []
    turns = [
        ScriptedTurn(tool_calls=(ScriptedToolCall(name=a.name, arguments=a.arguments),))
        for a in actions or []
    ] + [ScriptedTurn(content="Is there anything else I can help you with?")]
    trajectory = run_episode(
        domain,
        task,
        lambda env: FakeAgent(turns, tools=env.get_tools()),
        lambda env, t: FakeUser(["Hi, I need help.", "###STOP###"]),
        seed=0,
        agent_model="gold-replay",
        user_model="scripted",
    )
    return score(trajectory, _NO_PENALTY, task).task_reward


def validate(domain: str, task: Task) -> None:
    """Raise ``InvalidTaskError`` unless the task's gold actions hold up."""
    env = registry.get_env_constructor(domain)()
    writes = {n for n, t in get_tool_types(env.tools).items() if t == ToolType.WRITE}
    actions = task.evaluation_criteria.actions if task.evaluation_criteria else []
    before = env.get_db_hash()
    for a in actions or []:
        try:
            env.use_tool(a.name, **a.arguments)
        except Exception as exc:
            raise InvalidTaskError(f"gold action {a.name} failed: {exc}") from exc
    changed = env.get_db_hash() != before
    if changed != any(a.name in writes for a in actions or []):
        raise InvalidTaskError("database change doesn't match the gold actions")
    if replay_gold(domain, task) != 1.0:
        raise InvalidTaskError("replaying the gold actions doesn't earn reward 1")


def generate(
    domain: str,
    db: dict[str, Any],
    templates: dict[str, tuple[Template, float]],
    n: int,
    seed: int,
    guard: LeakageGuard | None = None,
    max_attempts_per_task: int = 20,
) -> tuple[list[SynthTask], Counter[str]]:
    """Up to ``n`` validated, distinct tasks, sampled by template weight.

    With a ``guard`` (always, outside tests), tasks touching test-split entities or
    copying test wording are rejected before validation.
    """
    rng = random.Random(seed)
    names = sorted(templates)
    weights = [templates[k][1] for k in names]
    tasks: list[SynthTask] = []
    stats: Counter[str] = Counter()
    seen: set[str] = set()
    for attempt in range(n * max_attempts_per_task):
        if len(tasks) >= n:
            break
        name = rng.choices(names, weights)[0]
        task_id = f"synth-{domain}-s{seed}-{attempt}"
        candidate = templates[name][0](db, random.Random(f"{seed}-{attempt}"), task_id)
        if candidate is None:
            stats["precondition_not_met"] += 1
            continue
        if guard is not None and (leak := guard.check(candidate)) is not None:
            stats[f"leak:{leak}"] += 1
            continue
        if (sig := _signature(candidate.task)) in seen:
            stats["duplicate"] += 1
            continue
        try:
            validate(domain, candidate.task)
        except InvalidTaskError:
            stats["invalid"] += 1
            continue
        seen.add(sig)
        tasks.append(candidate)
        stats[f"kept:{name}"] += 1
    return tasks, stats
