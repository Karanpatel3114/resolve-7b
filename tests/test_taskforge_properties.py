"""Property tests: for any seed, generated tasks are verifiable and never touch test entities."""

from __future__ import annotations

import json
import random
from pathlib import Path

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from resolve.taskforge import airline, retail
from resolve.taskforge.dedupe import LeakageGuard
from resolve.taskforge.generate import generate, replay_gold

FIXTURES = Path(__file__).parent / "fixtures/tau2_data/tau2/domains"
DBS = {d: json.loads((FIXTURES / d / "db.json").read_text()) for d in ("retail", "airline")}
TEMPLATES = {"retail": retail.TEMPLATES, "airline": airline.TEMPLATES}
FAST = settings(max_examples=15, deadline=None, suppress_health_check=[HealthCheck.too_slow])


@FAST
@given(domain=st.sampled_from(["retail", "airline"]), seed=st.integers(0, 10_000))
def test_every_generated_task_earns_reward_one_for_its_gold(domain: str, seed: int) -> None:
    tasks, stats = generate(domain, DBS[domain], TEMPLATES[domain], n=2, seed=seed)
    assert tasks and stats["invalid"] == 0
    for synth in tasks:
        assert replay_gold(domain, synth.task) == 1.0


TAMPER = {  # write tool -> (argument, function giving a different valid value)
    "cancel_pending_order": (
        "reason",
        lambda v: "ordered by mistake" if v == "no longer needed" else "no longer needed",
    ),
    "modify_pending_order_address": ("address1", lambda v: v + " Annex"),
    "modify_user_address": ("address1", lambda v: v + " Annex"),
    "update_reservation_baggages": ("total_baggages", lambda v: v + 1),
    "update_reservation_flights": ("cabin", lambda v: "business" if v != "business" else "economy"),
}


@FAST
@given(domain=st.sampled_from(["retail", "airline"]), seed=st.integers(0, 10_000))
def test_tampered_gold_write_fails(domain: str, seed: int) -> None:
    """Changing a written argument must lose the reward: rewards aren't vacuous."""
    tasks, _ = generate(domain, DBS[domain], TEMPLATES[domain], n=3, seed=seed)
    for synth in tasks:
        actions = synth.task.evaluation_criteria.actions
        write = actions[-1]
        if write.name not in TAMPER:
            continue
        key, change = TAMPER[write.name]
        tampered = write.model_copy(
            update={"arguments": {**write.arguments, key: change(write.arguments[key])}}
        )
        try:
            reward = replay_gold(domain, synth.task, [*actions[:-1], tampered])
        except Exception:
            continue  # the tool rejected the tampered call outright: also not a success
        assert reward == 0.0


@FAST
@given(domain=st.sampled_from(["retail", "airline"]), seed=st.integers(0, 10_000))
def test_doing_nothing_fails_every_non_refusal_task(domain: str, seed: int) -> None:
    tasks, _ = generate(domain, DBS[domain], TEMPLATES[domain], n=3, seed=seed)
    assert tasks
    for synth in tasks:
        expected = (
            1.0 if synth.template.startswith("refuse") else 0.0
        )  # refusing is right for refusals
        assert replay_gold(domain, synth.task, []) == expected


@FAST
@given(domain=st.sampled_from(["retail", "airline"]), seed=st.integers(0, 10_000))
def test_guard_excludes_entities_for_any_seed(domain: str, seed: int) -> None:
    rng = random.Random(seed)
    users = sorted(DBS[domain]["users"])
    banned = {rng.choice(users)}
    tasks, _ = generate(domain, DBS[domain], TEMPLATES[domain], n=3, seed=seed,
                        guard=LeakageGuard(banned, [], threshold=0.5))  # fmt: skip
    assert all(not (synth.entity_ids & banned) for synth in tasks)
