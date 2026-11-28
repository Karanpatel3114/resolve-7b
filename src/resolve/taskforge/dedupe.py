"""Leakage guard: keep synthetic tasks away from tau2's official test split.

Test tasks are read for one purpose only, to build this guard:

- **entities:** every id in a test task's gold actions and every id-shaped
  string in its instructions, plus the users behind them: users named in the
  instructions by email or by full name and zip, users looked up by name and
  zip, and the owner of every order or reservation found. The same extraction
  runs on each synthetic task (not only the ids its template declares), and any
  overlap rejects it.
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

from resolve.config import load_config
from resolve.taskforge.base import SynthTask

logger = logging.getLogger(__name__)

# Token shapes worth looking up; only tokens that are real users, orders or reservations count.
ID_PATTERNS = (
    re.compile(r"#[A-Z]\d{7}"),  # retail order
    re.compile(r"\b[a-z]+_[a-z]+_\d{3,4}\b"),  # user id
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
    parts = (
        instructions.reason_for_call,
        instructions.known_info,
        instructions.unknown_info,
        instructions.task_instructions,
    )
    return " ".join(p for p in parts if p)


def candidate_strings(task: Task) -> set[str]:
    """Every string in the gold arguments and every id-shaped token in the instructions."""
    found: set[str] = set()
    for action in (task.evaluation_criteria.actions if task.evaluation_criteria else None) or []:
        found.update(_strings(action.arguments))
    text = instruction_text(task)
    for pattern in ID_PATTERNS:
        found.update(pattern.findall(text))
    return found


def trigrams(text: str) -> set[tuple[str, ...]]:
    words = re.findall(r"[a-z0-9#]+", text.lower())
    return {tuple(words[i : i + 3]) for i in range(len(words) - 2)}


def jaccard(a: set[tuple[str, ...]], b: set[tuple[str, ...]]) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


class DomainIndex:
    """Lookups from a domain database for resolving who a task is about."""

    def __init__(self, db: Any) -> None:
        self.name_zip: dict[tuple[str, str, str], str] = {}
        self.emails: dict[str, str] = {}
        self.owners: dict[str, str] = {}
        self.user_ids: set[str] = set(getattr(db, "users", {}))
        for user in getattr(db, "users", {}).values():
            name, address = getattr(user, "name", None), getattr(user, "address", None)
            if name is not None and address is not None and hasattr(name, "first_name"):
                key = (name.first_name, name.last_name, getattr(address, "zip", ""))
                self.name_zip[key] = user.user_id
            if getattr(user, "email", None):
                self.emails[user.email] = user.user_id
        for collection in ("orders", "reservations"):
            for record_id, record in getattr(db, collection, {}).items():
                self.owners[record_id] = record.user_id

    def resolve(self, task: Task) -> set[str]:
        """Users, orders and reservations ``task`` touches (shared catalog items don't count).

        Includes users looked up or named (email, or full name with zip) and the owner of
        every order or reservation.
        """
        found = {c for c in candidate_strings(task) if c in self.user_ids or c in self.owners}
        for action in (
            task.evaluation_criteria.actions if task.evaluation_criteria else None
        ) or []:
            if action.name == "find_user_id_by_name_zip":
                a = action.arguments
                key = (a.get("first_name", ""), a.get("last_name", ""), a.get("zip", ""))
                if key in self.name_zip:
                    found.add(self.name_zip[key])
        text = instruction_text(task)
        found |= {uid for email, uid in self.emails.items() if email in text}
        found |= {
            uid
            for (first, last, zip_code), uid in self.name_zip.items()
            if f"{first} {last}" in text and zip_code and zip_code in text
        }
        found |= {self.owners[i] for i in list(found) if i in self.owners}
        return found


class LeakageGuard:
    """Rejects synthetic tasks that touch test entities or copy test wording."""

    def __init__(
        self,
        entities: set[str],
        test_texts: list[str],
        threshold: float,
        index: DomainIndex | None = None,
    ) -> None:
        self.entities = entities
        self.test_grams = [trigrams(t) for t in test_texts]
        self.threshold = threshold
        self.index = index

    def max_similarity(self, task: Task) -> float:
        grams = trigrams(instruction_text(task))
        return max((jaccard(grams, g) for g in self.test_grams), default=0.0)

    def check(self, synth: SynthTask) -> str | None:
        """The reason to reject ``synth``, or None if it is clean."""
        touched = set(synth.entity_ids)  # what the template declares...
        if self.index is not None:
            touched |= self.index.resolve(synth.task)  # ...and what the task actually touches
        if touched & self.entities:
            return "test_entity"
        if self.max_similarity(synth.task) > self.threshold:
            return "near_duplicate"
        return None


def build_guard(domain: str, threshold: float) -> LeakageGuard:
    """Build the guard from ``domain``'s official test split."""
    loader = registry.get_task_splits_loader(domain)
    test_ids = set(loader()["test"]) if loader is not None else set()
    test_tasks = [t for t in registry.get_tasks_loader(domain)() if t.id in test_ids]
    index = DomainIndex(registry.get_env_constructor(domain)().tools.db)
    entities: set[str] = set()
    for t in test_tasks:
        entities |= index.resolve(t)
    texts = [instruction_text(t) for t in test_tasks]
    return LeakageGuard(entities, texts, threshold, index=index)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", required=True)
    parser.add_argument("--tasks", required=True, help="JSONL written by resolve.taskforge")
    parser.add_argument("--config", default="configs/data/taskforge.yaml")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    from resolve.taskforge.pool import TaskforgeConfig

    config = load_config(args.config, TaskforgeConfig)
    guard = build_guard(args.domain, config.near_duplicate_threshold)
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
