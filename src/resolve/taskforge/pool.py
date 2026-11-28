"""Write and load synthetic task pools (a JSONL file plus a manifest)."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

from pydantic import Field
from tau2.data_model.tasks import Task
from tau2.registry import registry

from resolve.config import StrictModel
from resolve.taskforge import airline, retail
from resolve.taskforge.base import GENERATOR_VERSION
from resolve.taskforge.dedupe import build_guard
from resolve.taskforge.generate import generate
from resolve.tau2_data import TAU2_COMMIT

logger = logging.getLogger(__name__)
TEMPLATES = {"retail": retail.TEMPLATES, "airline": airline.TEMPLATES}


class TaskforgeConfig(StrictModel):
    near_duplicate_threshold: float = Field(gt=0, le=1)
    max_attempts_per_task: int = Field(gt=0)


def write_pool(
    domain: str, n: int, seed: int, out: Path, config: TaskforgeConfig
) -> dict[str, object]:
    """Generate, validate and leakage-check ``n`` tasks; write the pool and its manifest."""
    db = registry.get_env_constructor(domain)().tools.db.model_dump(mode="json")
    guard = build_guard(domain, config.near_duplicate_threshold)
    tasks, stats = generate(
        domain,
        db,
        TEMPLATES[domain],
        n=n,
        seed=seed,
        guard=guard,
        max_attempts_per_task=config.max_attempts_per_task,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps(
            {
                "template": t.template,
                "entity_ids": sorted(t.entity_ids),
                "task": t.task.model_dump(mode="json"),
            },
            sort_keys=True,
        )
        for t in tasks
    ]
    out.write_text("\n".join(lines) + "\n")
    manifest = {
        "domain": domain,
        "generator_version": GENERATOR_VERSION,
        "seed": seed,
        "requested": n,
        "generated": len(tasks),
        "tau2_commit": TAU2_COMMIT,
        "near_duplicate_threshold": config.near_duplicate_threshold,
        "distinct_template_targets": len({(t.template, _target(t.task)) for t in tasks}),
        "max_similarity_to_test": round(
            max((guard.max_similarity(t.task) for t in tasks), default=0), 3
        ),
        "test_entities_excluded": len(guard.entities),
        "stats": dict(sorted(stats.items())),
        "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
    }
    Path(f"{out}.manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def _target(task: Task) -> str:
    """The write a task asks for (or its last action for refusals), ignoring the login method."""
    actions = task.evaluation_criteria.actions if task.evaluation_criteria else None
    last = (actions or [None])[-1]
    return json.dumps([last.name, last.arguments], sort_keys=True) if last else ""


def load_pool(path: Path) -> list[Task]:
    """The tau2 tasks in a pool file."""
    with path.open() as f:
        return [Task.model_validate(json.loads(line)["task"]) for line in f if line.strip()]
