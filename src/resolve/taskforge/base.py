"""Shared building blocks for taskforge templates."""

from __future__ import annotations

import random
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, ConfigDict
from tau2.data_model.tasks import (
    Action,
    EvaluationCriteria,
    RewardType,
    StructuredUserInstructions,
    Task,
    UserScenario,
)

GENERATOR_VERSION = "taskforge-0.1"

# Customer tones, written for this project (not taken from any tau2 task).
PERSONAS = (
    "You are polite and keep your messages short.",
    "You are detail-oriented and want every step confirmed before anything changes.",
    "You are in a hurry and want this sorted out quickly.",
    "You are friendly but a little unsure, so you ask the agent to explain what will happen.",
    "You are direct and only share information when the agent asks for it.",
)


def describe_payment(method: dict[str, Any]) -> str:
    """How a customer would name a payment method unambiguously."""
    source = method.get("source", "")
    if source == "credit_card":
        return (
            f"{method.get('brand', '')} credit card ending in {method.get('last_four', '')}".strip()
        )
    if source == "paypal":
        return f"PayPal account ({method['id']})"
    return f"{source.replace('_', ' ')} {method['id']}"


class SynthTask(BaseModel):
    """A generated task plus where it came from."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    template: str
    task: Task
    entity_ids: frozenset[str]  # user, order, item ids touched (for leakage checks)


# A template takes the domain database (as plain dicts) and a seeded RNG and
# returns a task, or None when the sampled entities don't meet its preconditions.
Template = Callable[[dict[str, Any], random.Random, str], SynthTask | None]


def make_task(
    task_id: str,
    domain: str,
    *,
    reason: str,
    known: str,
    unknown: str,
    persona: str,
    actions: list[tuple[str, dict[str, Any]]],
    communicate: list[str] | None = None,
) -> Task:
    """A tau2 Task graded on final database state (plus stated facts when given)."""
    basis = [RewardType.DB] + ([RewardType.COMMUNICATE] if communicate else [])
    return Task(
        id=task_id,
        user_scenario=UserScenario(
            instructions=StructuredUserInstructions(
                domain=domain,
                reason_for_call=reason,
                known_info=known,
                unknown_info=unknown,
                task_instructions=persona,
            )
        ),
        evaluation_criteria=EvaluationCriteria(
            actions=[
                Action(action_id=f"{task_id}_{i}", name=name, arguments=args)
                for i, (name, args) in enumerate(actions)
            ],
            communicate_info=communicate or [],
            reward_basis=basis,
        ),
    )
