"""Score a trajectory with tau2-bench's verifiable checks, plus documented penalties.

The task reward is tau2-bench's own: the product of the deterministic checks
in the task's reward basis (final database state, environment assertions,
required actions, and the original "communicate" check: a case-insensitive
substring match, commas ignored). Two things differ from tau2's defaults,
both to keep rewards verifiable:

- ``NL_ASSERTION`` (natural-language assertions graded by an LLM judge) is
  dropped from the basis and reported in ``excluded_basis``.
- The "communicate" check uses tau2's original substring scorer, not its
  LLM-judge (semantic) scorer.

No model is ever called while scoring. For RL training only, ``total``
subtracts small penalties for invalid tool calls (an unknown tool, or arguments
that fail the tool's schema) and runaway conversations (step or error limit),
configured in ``configs/rewards/*.yaml``. Ordinary tool errors such as "order
not found" are legitimate lookups and are counted separately, never penalized.
Evaluation reports ``task_reward``.
"""

from __future__ import annotations

import logging
from functools import cache
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from tau2.data_model.message import AssistantMessage, ToolMessage
from tau2.data_model.semantic_communication import CommunicateScorer, CommunicateScoring
from tau2.data_model.tasks import RewardType, Task
from tau2.evaluator.evaluator import EvaluationType, evaluate_simulation
from tau2.registry import registry

from resolve.config import StrictModel
from resolve.rollout import Trajectory

logger = logging.getLogger(__name__)

EXCLUDED_BASIS = frozenset({RewardType.NL_ASSERTION})
SUCCESS_THRESHOLD = 1.0 - 1e-6
# Wall-clock timeouts are not penalized: they reflect server speed, not the agent.
RUNAWAY_TERMINATIONS = frozenset({"max_steps", "too_many_errors"})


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
    invalid_calls: int = Field(description="Unknown tool or arguments failing its schema")
    tool_errors: int = Field(description="Valid calls the environment answered with an error")
    penalty: float
    note: str | None = None
    total: float = Field(description="task_reward - penalty (what RL training uses)")

    @property
    def success(self) -> bool:
        return self.task_reward >= SUCCESS_THRESHOLD


def verifiable_task(task: Task) -> tuple[Task, list[str]]:
    """Return ``task`` without LLM-judged components in its reward basis, and what was dropped."""
    criteria = task.evaluation_criteria
    if criteria is None:
        raise ValueError(f"Task {task.id} has no evaluation criteria (tau2 would score it 1.0)")
    kept = [b for b in criteria.reward_basis if b not in EXCLUDED_BASIS]
    excluded = [b for b in criteria.reward_basis if b in EXCLUDED_BASIS]
    if not kept:
        raise ValueError(f"Task {task.id} has no verifiable reward components left")
    if kept == [RewardType.DB] and criteria.actions is None and criteria.env_assertions is None:
        raise ValueError(f"Task {task.id} checks only DB but has no reference actions")
    if not excluded:
        return task, []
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


@cache
def _agent_tools(domain: str) -> dict[str, Any]:
    return {t.name: t for t in registry.get_env_constructor(domain)().get_tools()}


def count_tool_calls(trajectory: Trajectory) -> tuple[int, int]:
    """(invalid calls, tool errors) made by the agent.

    Invalid: the tool doesn't exist or its arguments fail the tool's schema.
    Tool error: a valid call the environment answered with an error ("not found").
    """
    messages = trajectory.simulation_run().messages
    tools = _agent_tools(trajectory.domain)
    errored = {m.id for m in messages if isinstance(m, ToolMessage) and m.error}
    invalid = errors = 0
    for m in messages:
        if not isinstance(m, AssistantMessage):
            continue
        for call in m.tool_calls or []:
            tool = tools.get(call.name)
            try:
                valid = tool is not None and bool(tool.params.model_validate(call.arguments))
            except ValidationError:
                valid = False
            if not valid:
                invalid += 1
            elif call.id in errored:
                errors += 1
    return invalid, errors


def score(trajectory: Trajectory, config: RewardConfig, task: Task | None = None) -> RewardResult:
    """Score ``trajectory`` against ``task`` (default: the official task with its id)."""
    task = task or find_task(trajectory.domain, trajectory.task_id)
    if task.id != trajectory.task_id:
        raise ValueError(f"Trajectory is for {trajectory.task_id}, not {task.id}")
    scored_task, excluded = verifiable_task(task)
    note: str | None = None
    try:
        info = evaluate_simulation(
            simulation=trajectory.simulation_run(),
            task=scored_task,
            evaluation_type=EvaluationType.ALL,
            solo_mode=False,
            domain=trajectory.domain,
            communicate_scoring=CommunicateScoring(scorer=CommunicateScorer.SUBSTRING),
        )
        task_reward = float(info.reward)
        breakdown = {str(k.value): float(v) for k, v in (info.reward_breakdown or {}).items()}
    except Exception as exc:  # e.g. a strict replay mismatch: a failure, not a crash
        logger.warning("Scoring %s failed: %r", trajectory.task_id, exc)
        task_reward, breakdown, note = 0.0, {}, f"scoring error: {exc!r}"
    invalid, tool_errors = count_tool_calls(trajectory)
    penalty = min(config.invalid_call_penalty * invalid, config.invalid_call_penalty_cap)
    if trajectory.termination_reason in RUNAWAY_TERMINATIONS:
        penalty += config.runaway_penalty
    assert scored_task.evaluation_criteria is not None  # guaranteed by verifiable_task
    return RewardResult(
        task_id=task.id,
        task_reward=task_reward,
        reward_basis=[str(b.value) for b in scored_task.evaluation_criteria.reward_basis],
        excluded_basis=excluded,
        breakdown=breakdown,
        termination_reason=trajectory.termination_reason,
        invalid_calls=invalid,
        tool_errors=tool_errors,
        penalty=penalty,
        total=task_reward - penalty,
        note=note,
    )
