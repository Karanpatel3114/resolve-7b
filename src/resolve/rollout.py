"""Run one customer conversation in a tau2-bench environment and save it.

A rollout is one task, one trial: a fresh copy of the domain's database, our
agent, the simulated customer, and tau2's own orchestrator deciding whose turn
it is and when the conversation ends. The result is a ``Trajectory``: the full
tau2 transcript plus the metadata needed to score, compare and reproduce it.
Scoring happens separately (``resolve.rewards``), so a saved trajectory can be
re-scored later without re-running any model.
"""

from __future__ import annotations

import gzip
import logging
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from litellm.exceptions import (
    APIConnectionError,
    ContextWindowExceededError,
    InternalServerError,
    ServiceUnavailableError,
)
from litellm.exceptions import Timeout as LiteLLMTimeout
from pydantic import BaseModel, ConfigDict, Field
from tau2.config import DEFAULT_MAX_ERRORS, DEFAULT_MAX_STEPS
from tau2.data_model.simulation import SimulationRun, TerminationReason
from tau2.data_model.tasks import Task
from tau2.environment.environment import Environment
from tau2.orchestrator.orchestrator import Orchestrator, Role
from tau2.registry import registry

from resolve.config import StrictModel

logger = logging.getLogger(__name__)

AgentFactory = Callable[[Environment], Any]
UserFactory = Callable[[Environment, Task], Any]


class RolloutSettings(StrictModel):
    """Conversation limits. Defaults are tau2-bench's own."""

    max_steps: int = Field(default=DEFAULT_MAX_STEPS, gt=0)
    max_errors: int = Field(default=DEFAULT_MAX_ERRORS, gt=0)
    timeout_s: float | None = Field(default=None, gt=0)


class Trajectory(BaseModel):
    """One finished conversation, with enough metadata to score and reproduce it."""

    model_config = ConfigDict(frozen=True)

    domain: str
    task_id: str
    trial: int = Field(ge=0)
    seed: int
    agent_model: str
    user_model: str
    simulation: dict[str, Any] = Field(description="tau2 SimulationRun, serialized")
    agent_settings: dict[str, Any] = Field(default_factory=dict, description="Endpoint settings")
    user_settings: dict[str, Any] = Field(default_factory=dict, description="Endpoint settings")
    rollout_settings: dict[str, Any] = Field(default_factory=dict)
    error: str | None = Field(default=None, description="Exception that ended the conversation")

    @property
    def termination_reason(self) -> str:
        return str(self.simulation["termination_reason"])

    def simulation_run(self) -> SimulationRun:
        """Rebuild tau2's typed SimulationRun (for its evaluator)."""
        return SimulationRun.model_validate(self.simulation)


INFRASTRUCTURE_ERRORS = (
    APIConnectionError,
    InternalServerError,
    ServiceUnavailableError,
    LiteLLMTimeout,
    ConnectionError,
    TimeoutError,
)


def _error_reason(exc: Exception, to_role: Any) -> TerminationReason:
    """Who is to blame for an exception that escaped the orchestrator."""
    if isinstance(exc, ContextWindowExceededError):
        return TerminationReason.CONTEXT_WINDOW_EXCEEDED
    if isinstance(exc, INFRASTRUCTURE_ERRORS):
        return TerminationReason.INFRASTRUCTURE_ERROR
    return TerminationReason.USER_ERROR if to_role == Role.USER else TerminationReason.AGENT_ERROR


def run_episode(
    domain: str,
    task: Task,
    make_agent: AgentFactory,
    make_user: UserFactory,
    *,
    seed: int,
    trial: int = 0,
    agent_model: str,
    user_model: str,
    settings: RolloutSettings | None = None,
    agent_settings: dict[str, Any] | None = None,
    user_settings: dict[str, Any] | None = None,
) -> Trajectory:
    """Run ``task`` once and return its trajectory.

    The agent and user are built from factories so their tools are bound to the
    same fresh environment the orchestrator executes tool calls in. tau2's
    orchestrator gives both participants this trial's ``seed`` (it overrides any
    seed in their settings) and keeps its default ``validate_communication=False``.

    If the agent or user raises (an empty or malformed model reply, a dropped
    connection, a context-window overflow), the conversation ends with the
    matching termination reason and the partial transcript is kept; it scores 0.
    """
    settings = settings or RolloutSettings()
    environment: Environment = registry.get_env_constructor(domain)()
    orchestrator = Orchestrator(
        domain=domain,
        agent=make_agent(environment),
        user=make_user(environment, task),
        environment=environment,
        task=task,
        max_steps=settings.max_steps,
        max_errors=settings.max_errors,
        seed=seed,
        timeout=settings.timeout_s,
    )
    error: str | None = None
    try:
        simulation: SimulationRun = orchestrator.run()
    except Exception as exc:
        error = repr(exc)
        logger.warning("Conversation %s trial %d ended by %s", task.id, trial, error)
        orchestrator.done = True
        orchestrator.termination_reason = _error_reason(exc, orchestrator.to_role)
        simulation = orchestrator._finalize()
    return Trajectory(
        domain=domain,
        task_id=task.id,
        trial=trial,
        seed=seed,
        agent_model=agent_model,
        user_model=user_model,
        simulation=simulation.model_dump(mode="json"),
        agent_settings=agent_settings or {},
        user_settings=user_settings or {},
        rollout_settings=settings.model_dump(),
        error=error,
    )


def save_trajectories(path: Path, trajectories: Iterable[Trajectory]) -> int:
    """Write trajectories as gzip-compressed JSON lines. Returns how many were written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for trajectory in trajectories:
            f.write(trajectory.model_dump_json() + "\n")
            count += 1
    return count


def load_trajectories(path: Path) -> list[Trajectory]:
    """Read trajectories written by ``save_trajectories``."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [Trajectory.model_validate_json(line) for line in f if line.strip()]
