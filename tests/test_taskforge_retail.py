"""Retail templates emit well-formed tau2 tasks with policy-shaped gold actions."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest
from tau2.registry import registry

from resolve.taskforge.retail import TEMPLATES

DB = json.loads(
    (Path(__file__).parent / "fixtures/tau2_data/tau2/domains/retail/db.json").read_text()
)
WRITES = {
    "cancel_pending_order", "exchange_delivered_order_items", "modify_pending_order_address",
    "modify_pending_order_items", "modify_pending_order_payment", "modify_user_address",
    "return_delivered_order_items",
}  # fmt: skip
LOOKUPS = {"find_user_id_by_email", "find_user_id_by_name_zip"}


def generated(name: str, seeds: range = range(20)):  # type: ignore[no-untyped-def]
    template, _ = TEMPLATES[name]
    out = [template(DB, random.Random(s), f"t-{name}-{s}") for s in seeds]
    return [t for t in out if t is not None]


@pytest.mark.parametrize("name", sorted(TEMPLATES))
def test_template_emits_valid_tasks(name: str) -> None:
    tools = {t.name: t for t in registry.get_env_constructor("retail")().get_tools()}
    tasks = generated(name)
    assert tasks, f"{name} never met its preconditions on the fixture"
    for synth in tasks:
        task = synth.task
        assert synth.template == name and task.id.startswith(f"t-{name}-")
        instructions = task.user_scenario.instructions
        assert instructions.domain == "retail" and instructions.reason_for_call
        actions = task.evaluation_criteria.actions
        assert actions[0].name in LOOKUPS  # policy: authenticate first
        for a in actions:
            assert a.name in tools, a.name
            tools[a.name].params.model_validate(a.arguments)  # arguments fit the tool schema
        writes = [a for a in actions if a.name in WRITES]
        assert len(writes) == (0 if name.startswith("refuse") else 1)
        assert synth.entity_ids  # recorded for leakage checks


def test_cancel_uses_only_policy_reasons() -> None:
    reasons = {
        t.task.evaluation_criteria.actions[-1].arguments["reason"]
        for t in generated("cancel_pending")
    }
    assert reasons <= {"no longer needed", "ordered by mistake"} and reasons


def test_exchange_changes_exactly_one_option_to_an_available_variant() -> None:
    for synth in generated("exchange_delivered"):
        args = synth.task.evaluation_criteria.actions[-1].arguments
        old, new = args["item_ids"][0], args["new_item_ids"][0]
        product = next(p for p in DB["products"].values() if old in p["variants"])
        assert product["variants"][new]["available"]
        o1, o2 = product["variants"][old]["options"], product["variants"][new]["options"]
        assert sum(o1[k] != o2[k] for k in o1) == 1


def test_same_seed_same_task() -> None:
    template, _ = TEMPLATES["return_delivered"]
    a = template(DB, random.Random(5), "x")
    b = template(DB, random.Random(5), "x")
    assert a is not None and b is not None and a.task == b.task
