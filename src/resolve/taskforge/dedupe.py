"""Leakage guard: keep synthetic tasks away from tau2's official test split.

Test tasks are read for one purpose only, to build this guard:

- **entities:** every id in a test task's gold actions (order, user, item and
  reservation ids, and users looked up by name + zip, resolved to their id)
  and every id-shaped string in its instructions. A synthetic task touching
  any of them is rejected.
- **near-duplicates:** a synthetic task whose instructions share more than
  ``threshold`` of their word trigrams (Jaccard) with any test task is rejected.

``uv run python -m resolve.taskforge.dedupe --domain retail --tasks <file.jsonl>``
reports the check for a saved task file.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from collections.abc import Iterable
from typing import Any

from tau2.data_model.tasks import Task
from tau2.registry import registry

from resolve.taskforge.base import SynthTask

logger = logging.getLogger(__name__)

ID_PATTERNS = (
    re.compile(r"#W\d{7}"),  # retail order
    re.compile(r"\b[a-z]+_[a-z]+_\d{4}\b"),  # user id
    re.compile(r"\b\d{10}\b"),  # retail product / item id
    re.compile(r"\b[A-Z0-9]{6}\b"),  # airline reservation
)


def _strings(value: Any) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from _strings(v)
    elif isinstance(value, list | tuple):
        for v in value:
            yield from _strings(v)


def instruction_text(task: Task) -> str:
    instructions = task.user_scenario.instructions
    if isinstance(instructions, str):
        return instructions
    parts = (instructions.reason_for_call, instructions.known_info, instructions.unknown_info,
             instructions.task_instructions)  # fmt: skip
    return " ".join(p for p in parts if p)


def task_entities(task: Task, users_by_name_zip: dict[tuple[str, str, str], str]) -> set[str]:
    found: set[str] = set()
    for action in (task.evaluation_criteria.actions if task.evaluation_criteria else None) or []:
        args = action.arguments
        found.update(_strings(args))
        if action.name == "find_user_id_by_name_zip":
            key = (args.get("first_name", ""), args.get("last_name", ""), args.get("zip", ""))
            if key in users_by_name_zip:
                found.add(users_by_name_zip[key])
    text = instruction_text(task)
    for pattern in ID_PATTERNS:
        found.update(pattern.findall(text))
    return found


def trigrams(text: str) -> set[tuple[str, ...]]:
    words = re.findall(r"[a-z0-9#]+", text.lower())
    return {tuple(words[i : i + 3]) for i in range(len(words) - 2)}


def jaccard(a: set[tuple[str, ...]], b: set[tuple[str, ...]]) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


class LeakageGuard:
    """Rejects synthetic tasks that touch test entities or copy test wording."""

    def __init__(self, entities: set[str], test_texts: list[str], threshold: float) -> None:
        self.entities = entities
        self.test_grams = [trigrams(t) for t in test_texts]
        self.threshold = threshold

    def max_similarity(self, task: Task) -> float:
        grams = trigrams(instruction_text(task))
        return max((jaccard(grams, g) for g in self.test_grams), default=0.0)

    def check(self, synth: SynthTask) -> str | None:
        """The reason to reject ``synth``, or None if it is clean."""
        if synth.entity_ids & self.entities:
            return "test_entity"
        if self.max_similarity(synth.task) > self.threshold:
            return "near_duplicate"
        return None


def build_guard(domain: str, threshold: float) -> LeakageGuard:
    """Build the guard from ``domain``'s official test split."""
    loader = registry.get_task_splits_loader(domain)
    test_ids = set(loader()["test"]) if loader is not None else set()
    test_tasks = [t for t in registry.get_tasks_loader(domain)() if t.id in test_ids]
    users: dict[tuple[str, str, str], str] = {}
    db = registry.get_env_constructor(domain)().tools.db
    for user in getattr(db, "users", {}).values():
        name, address = getattr(user, "name", None), getattr(user, "address", None)
        if name is not None and address is not None and hasattr(name, "first_name"):
            users[(name.first_name, name.last_name, getattr(address, "zip", ""))] = user.user_id
    entities: set[str] = set()
    for t in test_tasks:
        entities |= task_entities(t, users)
    return LeakageGuard(entities, [instruction_text(t) for t in test_tasks], threshold)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", required=True)
    parser.add_argument("--tasks", required=True, help="JSONL written by resolve.taskforge")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    guard = build_guard(args.domain, args.threshold)
    worst = 0.0
    with open(args.tasks) as f:
        for line in f:
            task = Task.model_validate(json.loads(line)["task"])
            worst = max(worst, guard.max_similarity(task))
    logger.info(
        "test entities: %d, max similarity to a test task: %.3f", len(guard.entities), worst
    )


if __name__ == "__main__":
    main()
