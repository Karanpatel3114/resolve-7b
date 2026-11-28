"""Turn scored trajectories into the metrics the README reports.

Per conversation we extract a few facts (``EpisodeSummary``); per domain we
aggregate them (``DomainMetrics``):

- pass^1 and pass^k: tau-bench's estimator. A task with ``c`` successes in
  ``n`` trials contributes C(c, k) / C(n, k); pass^k is the mean over tasks.
- policy-violation rate: failed conversations with a forbidden write (an
  executed write the reference solution doesn't contain; list order and
  int-vs-float don't matter, tau2's ``compare_args`` is respected) or a
  wrongful refusal (the task needed writes, the agent made none, the
  conversation ended normally, and the database is wrong).
- invalid-tool-call rate: unknown tools or schema-invalid arguments, over all
  agent tool calls (ordinary "not found" tool errors are counted separately).
- agent turns (excluding tau2's fixed greeting) and transfer-to-human rate.
- how conversations ended (user stop, max steps, agent error, ...).

Every metric gets a 95% bootstrap confidence interval over tasks, because the
test splits are small (20-40 tasks). Failures of any kind count as failures.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from functools import cache
from math import comb

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from tau2.data_model.message import AssistantMessage, ToolCall, ToolMessage
from tau2.data_model.tasks import Action, Task
from tau2.environment.toolkit import ToolType, get_tool_types
from tau2.registry import registry

from resolve.rewards import RewardResult
from resolve.rollout import Trajectory

TRANSFER_TOOLS = frozenset({"transfer_to_human_agents"})
NORMAL_ENDINGS = frozenset({"user_stop", "agent_stop"})


class EpisodeSummary(BaseModel):
    """The facts about one conversation that metrics are computed from."""

    model_config = ConfigDict(frozen=True)

    domain: str
    task_id: str
    trial: int
    success: bool
    termination_reason: str
    agent_turns: int
    tool_calls: int
    invalid_calls: int
    tool_errors: int = 0
    forbidden_writes: int
    wrongful_refusal: bool
    transferred: bool

    @property
    def policy_violation(self) -> bool:
        return self.forbidden_writes > 0 or self.wrongful_refusal


class Estimate(BaseModel):
    """A point estimate with a 95% bootstrap confidence interval over tasks."""

    model_config = ConfigDict(frozen=True)

    value: float
    low: float
    high: float


class DomainMetrics(BaseModel):
    model_config = ConfigDict(frozen=True)

    domain: str
    n_tasks: int
    trials_per_task: int
    pass_hat: dict[int, Estimate] = Field(description="k -> pass^k")
    policy_violation_rate: Estimate
    invalid_call_rate: Estimate | None = Field(description="None when no tool calls were made")
    tool_error_rate: Estimate | None
    avg_agent_turns: Estimate
    transfer_rate: Estimate
    endings: dict[str, int] = Field(description="termination reason -> conversations")


@cache
def _write_tools(domain: str) -> frozenset[str]:
    env = registry.get_env_constructor(domain)()
    return frozenset(n for n, t in get_tool_types(env.tools).items() if t == ToolType.WRITE)


def _canonical(value: object) -> object:
    """Comparable form of tool arguments: list order and int-vs-float don't matter."""
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, dict):
        return tuple(sorted((k, _canonical(v)) for k, v in value.items()))
    if isinstance(value, list | tuple):
        return tuple(sorted((_canonical(v) for v in value), key=repr))
    return repr(value)


def _matches(action: Action, call: ToolCall) -> bool:
    if action.name != call.name:
        return False
    keys = action.compare_args if action.compare_args is not None else call.arguments.keys()
    return all(
        _canonical(call.arguments.get(k)) == _canonical(action.arguments.get(k)) for k in keys
    )


def count_forbidden_writes(executed: Sequence[ToolCall], gold: Sequence[Action]) -> int:
    """Executed writes not matched by a reference write (each reference write matches once)."""
    unmatched = list(gold)
    forbidden = 0
    for call in executed:
        hit = next((i for i, a in enumerate(unmatched) if _matches(a, call)), None)
        if hit is None:
            forbidden += 1
        else:
            unmatched.pop(hit)
    return forbidden


def summarize_episode(trajectory: Trajectory, result: RewardResult, task: Task) -> EpisodeSummary:
    """Extract metric inputs from one scored conversation."""
    messages = trajectory.simulation_run().messages
    writes = _write_tools(trajectory.domain)
    criteria = task.evaluation_criteria
    gold_writes = [a for a in (criteria.actions if criteria else None) or [] if a.name in writes]
    failed_ids = {m.id for m in messages if isinstance(m, ToolMessage) and m.error}

    calls = [c for m in messages if isinstance(m, AssistantMessage) for c in (m.tool_calls or [])]
    executed_writes = [c for c in calls if c.name in writes and c.id not in failed_ids]
    # A correct final outcome is never a violation; only failed conversations are checked.
    forbidden = 0 if result.success else count_forbidden_writes(executed_writes, gold_writes)
    refused = (
        bool(gold_writes)
        and not executed_writes
        and not result.success
        and trajectory.termination_reason in NORMAL_ENDINGS
    )
    assistant = [m for m in messages if isinstance(m, AssistantMessage)]
    greeting = 1 if messages and isinstance(messages[0], AssistantMessage) else 0
    return EpisodeSummary(
        domain=trajectory.domain,
        task_id=trajectory.task_id,
        trial=trajectory.trial,
        success=result.success,
        termination_reason=trajectory.termination_reason,
        agent_turns=len(assistant) - greeting,
        tool_calls=len(calls),
        invalid_calls=result.invalid_calls,
        tool_errors=result.tool_errors,
        forbidden_writes=forbidden,
        wrongful_refusal=refused,
        transferred=any(c.name in TRANSFER_TOOLS for c in calls),
    )


def pass_hat_k(successes: int, trials: int, k: int) -> float:
    """tau-bench's pass^k for one task: chance that k random trials of it all succeed."""
    if not 0 <= successes <= trials or not 1 <= k <= trials:
        raise ValueError(
            f"need 0 <= successes <= trials and 1 <= k <= trials, got {successes}, {trials}, {k}"
        )
    return comb(successes, k) / comb(trials, k)


def bootstrap(
    numerators: Sequence[float],
    denominators: Sequence[float] | None = None,
    n_resamples: int = 10_000,
    seed: int = 0,
) -> Estimate:
    """Ratio of sums over tasks, with a 95% percentile interval from resampling tasks.

    With no denominators this is the mean of the per-task values.
    """
    num = np.asarray(numerators, dtype=float)
    den = np.ones_like(num) if denominators is None else np.asarray(denominators, dtype=float)
    if num.size == 0 or num.shape != den.shape:
        raise ValueError("need one numerator and one denominator per task")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, num.size, size=(n_resamples, num.size))
    stats = num[idx].sum(axis=1) / np.maximum(den[idx].sum(axis=1), 1e-12)
    low, high = np.percentile(stats, [2.5, 97.5])
    value = float(num.sum() / max(float(den.sum()), 1e-12))
    return Estimate(value=value, low=float(low), high=float(high))


def aggregate(
    episodes: Sequence[EpisodeSummary],
    ks: Sequence[int] = (1, 4),
    n_resamples: int = 10_000,
    seed: int = 0,
    expected_task_ids: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, DomainMetrics]:
    """Per-domain metrics. Every task must have the same number of trials.

    Pass ``expected_task_ids`` (domain -> task ids) so a task that is missing
    entirely raises instead of silently inflating the averages.
    """
    by_domain: dict[str, dict[str, list[EpisodeSummary]]] = defaultdict(lambda: defaultdict(list))
    for e in episodes:
        by_domain[e.domain][e.task_id].append(e)
    for domain, ids in (expected_task_ids or {}).items():
        missing = set(ids) - set(by_domain.get(domain, {}))
        if missing:
            raise ValueError(f"{domain}: no episodes for tasks {sorted(missing)}")

    metrics: dict[str, DomainMetrics] = {}
    for domain, tasks in sorted(by_domain.items()):
        trial_counts = {len(eps) for eps in tasks.values()}
        if len(trial_counts) != 1:
            raise ValueError(f"{domain}: tasks have different trial counts {sorted(trial_counts)}")
        n = trial_counts.pop()
        too_big = [k for k in ks if k > n]
        if too_big:
            raise ValueError(f"{domain}: pass^k needs k <= trials ({n}), got {too_big}")
        groups = list(tasks.values())
        flat = [e for eps in groups for e in eps]

        def boot(num: Sequence[float], den: Sequence[float] | None = None) -> Estimate:
            return bootstrap(num, den, n_resamples=n_resamples, seed=seed)

        calls = [sum(e.tool_calls for e in eps) for eps in groups]
        has_calls = sum(calls) > 0
        metrics[domain] = DomainMetrics(
            domain=domain,
            n_tasks=len(groups),
            trials_per_task=n,
            pass_hat={
                k: boot([pass_hat_k(sum(e.success for e in eps), n, k) for eps in groups])
                for k in ks
            },
            policy_violation_rate=boot(
                [sum(e.policy_violation for e in eps) / n for eps in groups]
            ),
            invalid_call_rate=boot([sum(e.invalid_calls for e in eps) for eps in groups], calls)
            if has_calls
            else None,
            tool_error_rate=boot([sum(e.tool_errors for e in eps) for eps in groups], calls)
            if has_calls
            else None,
            avg_agent_turns=boot([sum(e.agent_turns for e in eps) / n for eps in groups]),
            transfer_rate=boot([sum(e.transferred for e in eps) / n for eps in groups]),
            endings=dict(Counter(e.termination_reason for e in flat)),
        )
    return metrics
