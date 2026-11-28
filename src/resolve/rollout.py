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
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field
from tau2.config import DEFAULT_MAX_ERRORS, DEFAULT_MAX_STEPS
from tau2.data_model.simulation import SimulationRun
from tau2.data_model.tasks import Task
from tau2.environment.environment import Environment
from tau2.orchestrator.orchestrator import Orchestrator
from tau2.registry import registry

from resolve.config import StrictModel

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

    @property
    def termination_reason(self) -> str:
        return str(self.simulation["termination_reason"])

    def simulation_run(self) -> SimulationRun:
        """Rebuild tau2's typed SimulationRun (for its evaluator)."""
        return SimulationRun.model_validate(self.simulation)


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
) -> Trajectory:
    """Run ``task`` once and return its trajectory.

    The agent and user are built from factories so their tools are bound to the
    same fresh environment the orchestrator executes tool calls in.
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
    simulation: SimulationRun = orchestrator.run()
    return Trajectory(
        domain=domain,
        task_id=task.id,
        trial=trial,
        seed=seed,
        agent_model=agent_model,
        user_model=user_model,
        simulation=simulation.model_dump(mode="json"),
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
