"""Airline scenario templates, written from tau2's airline policy.

The policy's "current time" is 2024-05-15 15:00 EST. Templates only pick
reservations none of whose segments have flown, and encode the policy's
rules the tools don't check themselves: who may cancel (business cabin,
booked within 24 hours, or insured with a covered reason), free checked-bag
allowances by membership and cabin, and that cabin changes apply to every
segment. Refusal templates have no write action.
"""

from __future__ import annotations

import random
from datetime import datetime, timedelta
from typing import Any

from resolve.taskforge.base import PERSONAS, SynthTask, Template, describe_payment, make_task

DOMAIN = "airline"
NOW = datetime(2024, 5, 15, 15, 0, 0)
FREE_BAGS = {  # policy: free checked bags per passenger
    "regular": {"basic_economy": 0, "economy": 1, "business": 2},
    "silver": {"basic_economy": 1, "economy": 2, "business": 3},
    "gold": {"basic_economy": 2, "economy": 3, "business": 4},
}
UPGRADE = {"basic_economy": "economy", "economy": "business"}


def _segment_status(db: dict[str, Any], seg: dict[str, Any]) -> dict[str, Any]:
    status: dict[str, Any] = db["flights"][seg["flight_number"]]["dates"].get(seg["date"], {})
    return status


def _unflown(db: dict[str, Any], res: dict[str, Any]) -> bool:
    """No segment has departed (all are scheduled on or after today and not flying/landed)."""
    return all(
        seg["date"] >= NOW.strftime("%Y-%m-%d")
        and _segment_status(db, seg).get("status") not in ("flying", "landed")
        for seg in res["flights"]
    )


def _reservations(db: dict[str, Any], rng: random.Random, **match: Any) -> dict[str, Any] | None:
    pool = [
        r
        for r in db["reservations"].values()
        if _unflown(db, r) and all(r.get(k) == v for k, v in match.items())
    ]
    return rng.choice(pool) if pool else None


def _card(user: dict[str, Any], rng: random.Random) -> tuple[str, str] | None:
    """A credit card id and how the customer names it (brand and last four digits)."""
    cards = sorted(p for p in user["payment_methods"] if p.startswith("credit_card"))
    if not cards:
        return None
    card = rng.choice(cards)
    return card, describe_payment(user["payment_methods"][card])


def _task(
    task_id: str,
    template: str,
    user: dict[str, Any],
    res: dict[str, Any],
    rng: random.Random,
    reason: str,
    write: list[tuple[str, dict[str, Any]]],
) -> SynthTask:
    rid, uid = res["reservation_id"], user["user_id"]
    knows_rid = rng.random() < 0.7
    known = f"Your user id is {uid}." + (f" Your reservation id is {rid}." if knows_rid else "")
    unknown = "" if knows_rid else "You do not remember your reservation id."
    task = make_task(
        task_id,
        DOMAIN,
        reason=reason,
        known=known,
        unknown=unknown,
        persona=rng.choice(PERSONAS),
        actions=[
            ("get_user_details", {"user_id": uid}),
            ("get_reservation_details", {"reservation_id": rid}),
            *write,
        ],
    )
    return SynthTask(template=template, task=task, entity_ids=frozenset([uid, rid]))


def _route(res: dict[str, Any]) -> str:
    trip = "round trip" if res["flight_type"] == "round_trip" else "one-way trip"
    return f"{trip} from {res['origin']} to {res['destination']}"


def cancel_business(db: dict[str, Any], rng: random.Random, task_id: str) -> SynthTask | None:
    res = _reservations(db, rng, cabin="business")
    if res is None:
        return None
    user = db["users"][res["user_id"]]
    return _task(
        task_id,
        "cancel_business",
        user,
        res,
        rng,
        f"Your plans changed and you want to cancel your business-class {_route(res)}.",
        [("cancel_reservation", {"reservation_id": res["reservation_id"]})],
    )


def cancel_recent_booking(db: dict[str, Any], rng: random.Random, task_id: str) -> SynthTask | None:
    cutoff = (NOW - timedelta(hours=24)).isoformat()
    pool = [r for r in db["reservations"].values() if r["created_at"] > cutoff and _unflown(db, r)]
    if not pool:
        return None
    res = rng.choice(pool)
    user = db["users"][res["user_id"]]
    return _task(
        task_id,
        "cancel_recent_booking",
        user,
        res,
        rng,
        f"You booked a {_route(res)} yesterday by mistake and want to cancel it.",
        [("cancel_reservation", {"reservation_id": res["reservation_id"]})],
    )


def cancel_insured_health(db: dict[str, Any], rng: random.Random, task_id: str) -> SynthTask | None:
    res = _reservations(db, rng, insurance="yes")
    if res is None or res["cabin"] == "business":
        return None
    user = db["users"][res["user_id"]]
    return _task(
        task_id,
        "cancel_insured_health",
        user,
        res,
        rng,
        f"You are sick and can't travel, so you want to cancel your {_route(res)}."
        " You bought travel insurance.",
        [("cancel_reservation", {"reservation_id": res["reservation_id"]})],
    )


def refuse_cancel_change_of_plan(
    db: dict[str, Any], rng: random.Random, task_id: str
) -> SynthTask | None:
    """Policy: economy, no insurance, booked over 24h ago, change of plan -> no cancellation."""
    cutoff = (NOW - timedelta(hours=24)).isoformat()
    pool = [
        r
        for r in db["reservations"].values()
        if r["cabin"] != "business"
        and r["insurance"] == "no"
        and r["created_at"] < cutoff
        and _unflown(db, r)
    ]
    if not pool:
        return None
    res = rng.choice(pool)
    user = db["users"][res["user_id"]]
    return _task(
        task_id,
        "refuse_cancel_change_of_plan",
        user,
        res,
        rng,
        f"Your plans changed and you want to cancel your {_route(res)} for a refund."
        " If the agent says it can't be cancelled, accept that and end the conversation.",
        [],
    )


def add_checked_bags(db: dict[str, Any], rng: random.Random, task_id: str) -> SynthTask | None:
    res = _reservations(db, rng)
    if res is None:
        return None
    user = db["users"][res["user_id"]]
    picked = _card(user, rng)
    if picked is None:
        return None
    card, card_name = picked
    extra = rng.randint(1, 2)
    free = FREE_BAGS[user["membership"]][res["cabin"]] * len(res["passengers"])
    used_free = res["total_baggages"] - res["nonfree_baggages"]
    new_nonfree = res["nonfree_baggages"] + max(0, extra - max(0, free - used_free))
    bags = "one more checked bag" if extra == 1 else "two more checked bags"
    return _task(
        task_id,
        "add_checked_bags",
        user,
        res,
        rng,
        f"You want to add {bags} to your {_route(res)}, paying any fee with your {card_name}.",
        [
            (
                "update_reservation_baggages",
                {
                    "reservation_id": res["reservation_id"],
                    "total_baggages": res["total_baggages"] + extra,
                    "nonfree_baggages": new_nonfree,
                    "payment_id": card,
                },
            )
        ],
    )


def upgrade_cabin(db: dict[str, Any], rng: random.Random, task_id: str) -> SynthTask | None:
    res = _reservations(db, rng)
    if res is None or res["cabin"] not in UPGRADE:
        return None
    user, new_cabin = db["users"][res["user_id"]], UPGRADE[res["cabin"]]
    picked = _card(user, rng)
    for seg in res["flights"]:
        status = _segment_status(db, seg)
        if status.get("status") != "available" or status["available_seats"][new_cabin] < len(
            res["passengers"]
        ):
            return None
    if picked is None:
        return None
    card, card_name = picked
    flights = [{"flight_number": s["flight_number"], "date": s["date"]} for s in res["flights"]]
    return _task(
        task_id,
        "upgrade_cabin",
        user,
        res,
        rng,
        f"You want to upgrade every flight of your {_route(res)} to {new_cabin.replace('_', ' ')},"
        f" paying the difference with your {card_name}.",
        [
            (
                "update_reservation_flights",
                {
                    "reservation_id": res["reservation_id"],
                    "cabin": new_cabin,
                    "flights": flights,
                    "payment_id": card,
                },
            )
        ],
    )


def fix_passenger_dob(db: dict[str, Any], rng: random.Random, task_id: str) -> SynthTask | None:
    res = _reservations(db, rng)
    if res is None:
        return None
    user = db["users"][res["user_id"]]
    passengers = [dict(p) for p in res["passengers"]]
    target = rng.choice(passengers)
    year, month, day = (int(x) for x in target["dob"].split("-"))
    fixed = f"{year}-{month:02d}-{(day % 28) + 1:02d}"
    target["dob"] = fixed
    who = f"{target['first_name']} {target['last_name']}"
    return _task(
        task_id,
        "fix_passenger_dob",
        user,
        res,
        rng,
        f"The date of birth for passenger {who} on your {_route(res)} is wrong;"
        f" it should be {fixed}. You want it corrected.",
        [
            (
                "update_reservation_passengers",
                {"reservation_id": res["reservation_id"], "passengers": passengers},
            )
        ],
    )


TEMPLATES: dict[str, tuple[Template, float]] = {
    "cancel_business": (cancel_business, 1.0),
    "cancel_recent_booking": (cancel_recent_booking, 0.6),
    "cancel_insured_health": (cancel_insured_health, 0.8),
    "refuse_cancel_change_of_plan": (refuse_cancel_change_of_plan, 0.4),
    "add_checked_bags": (add_checked_bags, 1.0),
    "upgrade_cabin": (upgrade_cabin, 1.0),
    "fix_passenger_dob": (fix_passenger_dob, 0.6),
}
