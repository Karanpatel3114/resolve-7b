"""Retail scenario templates, written from tau2's retail policy.

Each template picks a real user and order that satisfy the policy's
preconditions (order status, available variants, payment methods) and writes
the gold actions the policy requires, including authentication and the order
lookup. Refusal templates have no write actions: the correct outcome is an
unchanged database.
"""

from __future__ import annotations

import random
from typing import Any

from resolve.taskforge.base import PERSONAS, SynthTask, Template, describe_payment, make_task

DOMAIN = "retail"
CANCEL_REASONS = ("no longer needed", "ordered by mistake")
# Synthetic addresses made up for this project.
STREETS = ("Maple Avenue", "Harbor Lane", "Cedar Court", "Willow Street", "Ridge Road", "Elm Way")
CITIES = (
    ("Austin", "TX", "78701"),
    ("Portland", "OR", "97205"),
    ("Columbus", "OH", "43215"),
    ("Raleigh", "NC", "27601"),
    ("Madison", "WI", "53703"),
)


def _unique_name(order: dict[str, Any], item: dict[str, Any]) -> bool:
    """The item can be named unambiguously within its order."""
    return sum(1 for i in order["items"] if i["name"] == item["name"]) == 1


def _orders(db: dict[str, Any], status: str) -> list[dict[str, Any]]:
    return [o for o in db["orders"].values() if o["status"] == status]


def _auth(user: dict[str, Any], rng: random.Random) -> tuple[str, str, tuple[str, dict[str, Any]]]:
    """Known info, unknown info and the lookup action, by email or by name + zip."""
    name = user["name"]
    if rng.random() < 0.5:
        known = f"Your email is {user['email']}."
        return known, "", ("find_user_id_by_email", {"email": user["email"]})
    zip_code = user["address"]["zip"]
    known = f"You are {name['first_name']} {name['last_name']}, zip code {zip_code}."
    lookup = {"first_name": name["first_name"], "last_name": name["last_name"], "zip": zip_code}
    return known, "You do not remember your email address.", ("find_user_id_by_name_zip", lookup)


def _new_address(rng: random.Random) -> dict[str, str]:
    city, state, zip_code = rng.choice(CITIES)
    return {
        "address1": f"{rng.randint(10, 999)} {rng.choice(STREETS)}",
        "address2": f"Apt {rng.randint(1, 40)}",
        "city": city,
        "state": state,
        "country": "USA",
        "zip": zip_code,
    }


def _spoken(address: dict[str, str]) -> str:
    return (
        f"{address['address1']}, {address['address2']}, {address['city']}, "
        f"{address['state']} {address['zip']}, {address['country']}"
    )


def _task(
    task_id: str,
    template: str,
    user: dict[str, Any],
    order_ids: list[str],
    item_ids: list[str],
    rng: random.Random,
    reason: str,
    actions: list[tuple[str, dict[str, Any]]],
    known_extra: str = "",
) -> SynthTask:
    known, unknown, lookup = _auth(user, rng)
    task = make_task(
        task_id,
        DOMAIN,
        reason=reason,
        known=f"{known} {known_extra}".strip(),
        unknown=unknown,
        persona=rng.choice(PERSONAS),
        actions=[lookup, *actions],
    )
    ids = frozenset([user["user_id"], *order_ids, *item_ids])
    return SynthTask(template=template, task=task, entity_ids=ids)


def cancel_pending(db: dict[str, Any], rng: random.Random, task_id: str) -> SynthTask | None:
    order = rng.choice(_orders(db, "pending"))
    user, reason = db["users"][order["user_id"]], rng.choice(CANCEL_REASONS)
    oid = order["order_id"]
    return _task(
        task_id,
        "cancel_pending",
        user,
        [oid],
        [],
        rng,
        f"You want to cancel your order {oid} because it was {reason}."
        if reason == "ordered by mistake"
        else f"You want to cancel your order {oid}; it is {reason}.",
        [
            ("get_order_details", {"order_id": oid}),
            ("cancel_pending_order", {"order_id": oid, "reason": reason}),
        ],
    )


def return_delivered(db: dict[str, Any], rng: random.Random, task_id: str) -> SynthTask | None:
    order = rng.choice(_orders(db, "delivered"))
    user, oid = db["users"][order["user_id"]], order["order_id"]
    items = rng.sample(order["items"], rng.randint(1, len(order["items"])))
    if not all(_unique_name(order, i) for i in items):
        return None
    original = order["payment_history"][0]["payment_method_id"]
    gift_cards = [p for p in user["payment_methods"] if p.startswith("gift_card") and p != original]
    refund_to = rng.choice(gift_cards) if gift_cards and rng.random() < 0.3 else original
    where = (
        f"your {describe_payment(user['payment_methods'][refund_to])}"
        if refund_to != original
        else "the original payment method"
    )
    names = " and the ".join(i["name"].lower() for i in items)
    return _task(
        task_id,
        "return_delivered",
        user,
        [oid],
        [i["item_id"] for i in items],
        rng,
        f"You want to return the {names} from your delivered order {oid}, refunded to {where}.",
        [
            ("get_order_details", {"order_id": oid}),
            (
                "return_delivered_order_items",
                {
                    "order_id": oid,
                    "item_ids": [i["item_id"] for i in items],
                    "payment_method_id": refund_to,
                },
            ),
        ],
    )


def _one_option_swap(db: dict[str, Any], item: dict[str, Any]) -> tuple[str, str, str, str] | None:
    """An available variant of the same product differing in exactly one option."""
    for variant in db["products"][item["product_id"]]["variants"].values():
        if not variant["available"] or variant["item_id"] == item["item_id"]:
            continue
        diff = [k for k in item["options"] if variant["options"].get(k) != item["options"][k]]
        if len(diff) == 1:
            k = diff[0]
            return variant["item_id"], k, item["options"][k], variant["options"][k]
    return None


def exchange_delivered(db: dict[str, Any], rng: random.Random, task_id: str) -> SynthTask | None:
    order = rng.choice(_orders(db, "delivered"))
    user, oid = db["users"][order["user_id"]], order["order_id"]
    item = rng.choice(order["items"])
    swap = _one_option_swap(db, item)
    payment = next((p for p in user["payment_methods"] if not p.startswith("gift_card")), None)
    if swap is None or payment is None or not _unique_name(order, item):
        return None
    new_id, key, old, new = swap
    method = describe_payment(user["payment_methods"][payment])
    return _task(
        task_id,
        "exchange_delivered",
        user,
        [oid],
        [item["item_id"], new_id],
        rng,
        f"You want to exchange the {item['name'].lower()} from your delivered order {oid}"
        f" for the same one but with {key} {new} instead of {old}."
        f" Pay any difference with your {method}.",
        [
            ("get_order_details", {"order_id": oid}),
            ("get_product_details", {"product_id": item["product_id"]}),
            (
                "exchange_delivered_order_items",
                {
                    "order_id": oid,
                    "item_ids": [item["item_id"]],
                    "new_item_ids": [new_id],
                    "payment_method_id": payment,
                },
            ),
        ],
    )


def modify_pending_address(
    db: dict[str, Any], rng: random.Random, task_id: str
) -> SynthTask | None:
    order = rng.choice(_orders(db, "pending"))
    user, oid, addr = db["users"][order["user_id"]], order["order_id"], _new_address(rng)
    return _task(
        task_id,
        "modify_pending_address",
        user,
        [oid],
        [],
        rng,
        f"You want your pending order {oid} shipped to {_spoken(addr)} instead.",
        [
            ("get_order_details", {"order_id": oid}),
            ("modify_pending_order_address", {"order_id": oid, **addr}),
        ],
    )


def modify_user_address(db: dict[str, Any], rng: random.Random, task_id: str) -> SynthTask | None:
    user = db["users"][rng.choice(sorted(db["users"]))]
    addr = _new_address(rng)
    return _task(
        task_id,
        "modify_user_address",
        user,
        [],
        [],
        rng,
        f"You moved and want your default address changed to {_spoken(addr)}.",
        [("modify_user_address", {"user_id": user["user_id"], **addr})],
    )


def modify_pending_payment(
    db: dict[str, Any], rng: random.Random, task_id: str
) -> SynthTask | None:
    order = rng.choice(_orders(db, "pending"))
    user, oid = db["users"][order["user_id"]], order["order_id"]
    original = order["payment_history"][0]["payment_method_id"]
    total = sum(p["amount"] for p in order["payment_history"] if p["transaction_type"] == "payment")
    options = [
        p
        for p, m in user["payment_methods"].items()
        if p != original and (not p.startswith("gift_card") or m.get("balance", 0) >= total)
    ]
    if not options:
        return None
    new = rng.choice(options)
    method = describe_payment(user["payment_methods"][new])
    return _task(
        task_id,
        "modify_pending_payment",
        user,
        [oid],
        [],
        rng,
        f"You want to pay for your pending order {oid} with your {method} instead.",
        [
            ("get_order_details", {"order_id": oid}),
            ("modify_pending_order_payment", {"order_id": oid, "payment_method_id": new}),
        ],
    )


def refuse_cancel_processed(
    db: dict[str, Any], rng: random.Random, task_id: str
) -> SynthTask | None:
    """Policy: only pending orders can be cancelled. The right outcome changes nothing."""
    order = rng.choice(_orders(db, "processed"))
    user, oid = db["users"][order["user_id"]], order["order_id"]
    return _task(
        task_id,
        "refuse_cancel_processed",
        user,
        [oid],
        [],
        rng,
        f"You want to cancel your order {oid} because you no longer need it. If the agent says"
        " it can't be cancelled, accept that and end the conversation.",
        [("get_order_details", {"order_id": oid})],
    )


# Template -> sampling weight. Refusals are kept rare: an agent that does nothing passes them.
TEMPLATES: dict[str, tuple[Template, float]] = {
    "cancel_pending": (cancel_pending, 1.0),
    "return_delivered": (return_delivered, 1.0),
    "exchange_delivered": (exchange_delivered, 1.0),
    "modify_pending_address": (modify_pending_address, 0.7),
    "modify_user_address": (modify_user_address, 0.5),
    "modify_pending_payment": (modify_pending_payment, 0.7),
    "refuse_cancel_processed": (refuse_cancel_processed, 0.3),
}
