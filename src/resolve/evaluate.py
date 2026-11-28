"""Turn scored trajectories into the metrics the README reports.

Per conversation we extract a few facts (``EpisodeSummary``); per domain we
aggregate them (``DomainMetrics``):

- pass^1 and pass^k: tau-bench's estimator. A task with ``c`` successes in
  ``n`` trials contributes C(c, k) / C(n, k); pass^k is the mean over tasks.
- policy-violation rate: conversations with a forbidden write (a write tool
  call that is not in the task's reference solution) or a wrongful refusal
  (the task needed writes, the agent made none, and the database is wrong).
- invalid-tool-call rate: agent tool calls the environment rejected, over all
  agent tool calls.
- average agent turns and transfer-to-human rate.

Every metric gets a 95% bootstrap confidence interval over tasks, because the
test splits are small (20-40 tasks). Failures of any kind count as failures.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Sequence
from functools import cache
from math import comb

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from tau2.data_model.message import AssistantMessage, ToolMessage
from tau2.data_model.tasks import Task
from tau2.environment.toolkit import ToolType, get_tool_types
from tau2.registry import registry

from resolve.rewards import RewardResult
from resolve.rollout import Trajectory

TRANSFER_TOOLS = frozenset({"transfer_to_human_agents"})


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
    invalid_call_rate: Estimate
    avg_agent_turns: float
    transfer_rate: float


@cache
def _write_tools(domain: str) -> frozenset[str]:
    env = registry.get_env_constructor(domain)()
    return frozenset(n for n, t in get_tool_types(env.tools).items() if t == ToolType.WRITE)


def summarize_episode(trajectory: Trajectory, result: RewardResult, task: Task) -> EpisodeSummary:
    """Extract metric inputs from one scored conversation."""
    messages = trajectory.simulation_run().messages
    writes = _write_tools(trajectory.domain)
    gold = task.evaluation_criteria.actions if task.evaluation_criteria else None
    gold_writes = {
        (a.name, json.dumps(a.arguments, sort_keys=True)) for a in gold or [] if a.name in writes
    }
    failed_ids = {m.id for m in messages if isinstance(m, ToolMessage) and m.error}

    calls = [c for m in messages if isinstance(m, AssistantMessage) for c in (m.tool_calls or [])]
    executed_writes = [c for c in calls if c.name in writes and c.id not in failed_ids]
    forbidden = sum(
        1
        for c in executed_writes
        if (c.name, json.dumps(c.arguments, sort_keys=True)) not in gold_writes
    )
    return EpisodeSummary(
        domain=trajectory.domain,
        task_id=trajectory.task_id,
        trial=trajectory.trial,
        success=result.success,
        termination_reason=trajectory.termination_reason,
        agent_turns=sum(1 for m in messages if isinstance(m, AssistantMessage)),
        tool_calls=len(calls),
        invalid_calls=result.invalid_calls,
        forbidden_writes=forbidden,
        wrongful_refusal=bool(gold_writes) and not executed_writes and not result.success,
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
) -> dict[str, DomainMetrics]:
    """Per-domain metrics. Every task must have the same number of trials."""
    by_domain: dict[str, dict[str, list[EpisodeSummary]]] = defaultdict(lambda: defaultdict(list))
    for e in episodes:
        by_domain[e.domain][e.task_id].append(e)

    metrics: dict[str, DomainMetrics] = {}
    for domain, tasks in sorted(by_domain.items()):
        trial_counts = {len(eps) for eps in tasks.values()}
        if len(trial_counts) != 1:
            raise ValueError(f"{domain}: tasks have different trial counts {sorted(trial_counts)}")
        n = trial_counts.pop()
        groups = list(tasks.values())
        flat = [e for eps in groups for e in eps]

        def boot(num: Sequence[float], den: Sequence[float] | None = None) -> Estimate:
            return bootstrap(num, den, n_resamples=n_resamples, seed=seed)

        metrics[domain] = DomainMetrics(
            domain=domain,
            n_tasks=len(groups),
            trials_per_task=n,
            pass_hat={
                k: boot([pass_hat_k(sum(e.success for e in eps), n, k) for eps in groups])
                for k in ks
                if k <= n
            },
            policy_violation_rate=boot(
                [sum(e.policy_violation for e in eps) / n for eps in groups]
            ),
            invalid_call_rate=boot(
                [sum(e.invalid_calls for e in eps) for eps in groups],
                [sum(e.tool_calls for e in eps) for eps in groups],
            ),
            avg_agent_turns=float(np.mean([e.agent_turns for e in flat])),
            transfer_rate=float(np.mean([e.transferred for e in flat])),
        )
    return metrics
