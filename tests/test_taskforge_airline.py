"""Airline templates encode the policy's rules and their tasks validate in tau2's environment."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from resolve.taskforge.airline import FREE_BAGS, TEMPLATES
from resolve.taskforge.generate import generate, validate

DB = json.loads(
    (Path(__file__).parent / "fixtures/tau2_data/tau2/domains/airline/db.json").read_text()
)


def made(name: str, seeds: range = range(12)):  # type: ignore[no-untyped-def]
    template, _ = TEMPLATES[name]
    return [t for s in seeds if (t := template(DB, random.Random(s), f"a-{name}-{s}")) is not None]


@pytest.mark.parametrize("name", sorted(TEMPLATES))
def test_template_tasks_validate(name: str) -> None:
    tasks = made(name)
    assert tasks, f"{name} never met its preconditions on the fixture"
    for synth in tasks[:3]:
        actions = synth.task.evaluation_criteria.actions
        assert [a.name for a in actions[:2]] == ["get_user_details", "get_reservation_details"]
        validate("airline", synth.task)


def test_flown_reservations_are_never_used() -> None:
    for name in TEMPLATES:
        for synth in made(name):
            rid = synth.task.evaluation_criteria.actions[1].arguments["reservation_id"]
            dates = [s["date"] for s in DB["reservations"][rid]["flights"]]
            assert min(dates) >= "2024-05-15"


def test_only_policy_allowed_cancellations() -> None:
    allowed = {"TSTA01", "TSTA02", "TSTA04"}  # business / insured (health) / booked today
    for name in ("cancel_business", "cancel_insured_health", "cancel_recent_booking"):
        for synth in made(name):
            assert synth.task.evaluation_criteria.actions[-1].arguments["reservation_id"] in allowed
    for synth in made("refuse_cancel_change_of_plan"):
        assert synth.task.evaluation_criteria.actions[-1].name == "get_reservation_details"


def test_bag_fees_follow_membership_allowance() -> None:
    for synth in made("add_checked_bags"):
        args = synth.task.evaluation_criteria.actions[-1].arguments
        res = DB["reservations"][args["reservation_id"]]
        user = DB["users"][res["user_id"]]
        free = FREE_BAGS[user["membership"]][res["cabin"]] * len(res["passengers"])
        assert args["nonfree_baggages"] == max(0, args["total_baggages"] - free)


def test_generate_airline_end_to_end() -> None:
    tasks, stats = generate("airline", DB, TEMPLATES, n=8, seed=2)
    assert len(tasks) == 8 and stats["invalid"] == 0
