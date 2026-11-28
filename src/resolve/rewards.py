"""Score a trajectory with tau2-bench's verifiable checks, plus documented penalties.

The task reward is tau2-bench's own: the product of the deterministic checks
in the task's reward basis (final database state, environment assertions,
required actions, and the original exact-text "communicate" check). Two
things differ from tau2's defaults, both to keep rewards verifiable:

- ``NL_ASSERTION`` (natural-language assertions graded by an LLM judge) is
  dropped from the basis and reported in ``excluded_basis``.
- The "communicate" check uses tau2's original substring scorer, not its
  LLM-judge (semantic) scorer.

No model is ever called while scoring. For RL training only, ``total``
subtracts small penalties for invalid tool calls and runaway conversations
(configured in ``configs/rewards/*.yaml``). Evaluation reports ``task_reward``.
"""

from __future__ import annotations

from functools import cache

from pydantic import BaseModel, ConfigDict, Field
from tau2.data_model.message import ToolMessage
from tau2.data_model.semantic_communication import CommunicateScorer, CommunicateScoring
from tau2.data_model.tasks import RewardType, Task
from tau2.evaluator.evaluator import EvaluationType, evaluate_simulation
from tau2.registry import registry

from resolve.config import StrictModel
from resolve.rollout import Trajectory

EXCLUDED_BASIS = frozenset({RewardType.NL_ASSERTION})
SUCCESS_THRESHOLD = 1.0 - 1e-6
RUNAWAY_TERMINATIONS = frozenset({"max_steps", "too_many_errors", "timeout"})


class RewardConfig(StrictModel):
    """Training-reward shaping. Values live in configs/rewards/*.yaml."""

    invalid_call_penalty: float = Field(ge=0)
    invalid_call_penalty_cap: float = Field(ge=0)
    runaway_penalty: float = Field(ge=0)


class RewardResult(BaseModel):
    """Everything needed to explain one trajectory's score."""

    model_config = ConfigDict(frozen=True)

    task_id: str
    task_reward: float = Field(description="tau2 verifiable reward (what evaluation reports)")
    reward_basis: list[str]
    excluded_basis: list[str]
    breakdown: dict[str, float]
    termination_reason: str
    invalid_calls: int
    penalty: float
    total: float = Field(description="task_reward - penalty (what RL training uses)")

    @property
    def success(self) -> bool:
        return self.task_reward >= SUCCESS_THRESHOLD


def verifiable_task(task: Task) -> tuple[Task, list[str]]:
    """Return ``task`` without LLM-judged components in its reward basis, and what was dropped."""
    criteria = task.evaluation_criteria
    if criteria is None:
        return task, []
    excluded = [b for b in criteria.reward_basis if b in EXCLUDED_BASIS]
    if not excluded:
        return task, []
    kept = [b for b in criteria.reward_basis if b not in EXCLUDED_BASIS]
    if not kept:
        raise ValueError(f"Task {task.id} has no verifiable reward components left")
    new_criteria = criteria.model_copy(update={"reward_basis": kept})
    return task.model_copy(update={"evaluation_criteria": new_criteria}), [
        str(b.value) for b in excluded
    ]


@cache
def _official_tasks(domain: str) -> dict[str, Task]:
    return {t.id: t for t in registry.get_tasks_loader(domain)()}


def find_task(domain: str, task_id: str) -> Task:
    """Look up an official tau2 task (synthetic tasks are passed to ``score`` directly)."""
    return _official_tasks(domain)[task_id]


def count_invalid_calls(trajectory: Trajectory) -> int:
    """Agent tool calls the environment answered with an error."""
    return sum(
        1
        for m in trajectory.simulation_run().messages
        if isinstance(m, ToolMessage) and m.requestor == "assistant" and m.error
    )


def score(trajectory: Trajectory, config: RewardConfig, task: Task | None = None) -> RewardResult:
    """Score ``trajectory`` against ``task`` (default: the official task with its id)."""
    task = task or find_task(trajectory.domain, trajectory.task_id)
    if task.id != trajectory.task_id:
        raise ValueError(f"Trajectory is for {trajectory.task_id}, not {task.id}")
    scored_task, excluded = verifiable_task(task)
    info = evaluate_simulation(
        simulation=trajectory.simulation_run(),
        task=scored_task,
        evaluation_type=EvaluationType.ALL,
        solo_mode=False,
        domain=trajectory.domain,
        communicate_scoring=CommunicateScoring(scorer=CommunicateScorer.SUBSTRING),
    )
    invalid = count_invalid_calls(trajectory)
    penalty = min(config.invalid_call_penalty * invalid, config.invalid_call_penalty_cap)
    if trajectory.termination_reason in RUNAWAY_TERMINATIONS:
        penalty += config.runaway_penalty
    basis = scored_task.evaluation_criteria.reward_basis if scored_task.evaluation_criteria else []
    return RewardResult(
        task_id=task.id,
        task_reward=float(info.reward),
        reward_basis=[str(b.value) for b in basis],
        excluded_basis=excluded,
        breakdown={str(k.value): float(v) for k, v in (info.reward_breakdown or {}).items()},
        termination_reason=trajectory.termination_reason,
        invalid_calls=invalid,
        penalty=penalty,
        total=float(info.reward) - penalty,
    )
