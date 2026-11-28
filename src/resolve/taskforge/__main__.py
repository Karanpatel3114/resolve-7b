"""Generate a synthetic task pool.

``uv run python -m resolve.taskforge --domain retail --n 2000 --seed 1``


Writes ``<out>`` (one JSON line per task: template, entity ids, tau2 task) and
``<out>.manifest.json`` (generator version, seed, tau2 commit, template counts,
rejection and leak counts, worst similarity to a test instruction). Pools are
deterministic: the same version, seed and data reproduce the same file, so GPU
jobs regenerate them instead of downloading them (D-020).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path

from tau2.data_model.tasks import Task
from tau2.registry import registry

from resolve.config import StrictModel, load_config
from resolve.paths import DATA_DIR
from resolve.run import quiet_tau2
from resolve.taskforge import airline, retail
from resolve.taskforge.base import GENERATOR_VERSION
from resolve.taskforge.dedupe import build_guard
from resolve.taskforge.generate import generate
from resolve.tau2_data import TAU2_COMMIT

logger = logging.getLogger(__name__)
TEMPLATES = {"retail": retail.TEMPLATES, "airline": airline.TEMPLATES}


class TaskforgeConfig(StrictModel):
    near_duplicate_threshold: float


def write_pool(domain: str, n: int, seed: int, out: Path, threshold: float) -> dict[str, object]:
    """Generate, validate and leakage-check ``n`` tasks; write the pool and its manifest."""
    db = registry.get_env_constructor(domain)().tools.db.model_dump(mode="json")
    guard = build_guard(domain, threshold)
    tasks, stats = generate(domain, db, TEMPLATES[domain], n=n, seed=seed, guard=guard)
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
        "near_duplicate_threshold": threshold,
        "max_similarity_to_test": round(
            max((guard.max_similarity(t.task) for t in tasks), default=0), 3
        ),
        "test_entities_excluded": len(guard.entities),
        "stats": dict(sorted(stats.items())),
        "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
    }
    Path(f"{out}.manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def load_pool(path: Path) -> list[Task]:
    """The tau2 tasks in a pool file."""
    with path.open() as f:
        return [Task.model_validate(json.loads(line)["task"]) for line in f if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", choices=sorted(TEMPLATES), required=True)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--config", default="configs/data/taskforge.yaml")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    quiet_tau2()
    threshold = load_config(args.config, TaskforgeConfig).near_duplicate_threshold
    name = f"{args.domain}_synth_s{args.seed}.jsonl"
    out = args.out or DATA_DIR / "processed" / "tasks" / name
    manifest = write_pool(args.domain, args.n, args.seed, out, threshold)
    logger.info("Wrote %s tasks to %s: %s", manifest["generated"], out, manifest["stats"])


if __name__ == "__main__":
    main()
