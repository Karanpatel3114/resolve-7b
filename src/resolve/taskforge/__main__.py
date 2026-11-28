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
import logging
from pathlib import Path

from resolve.config import load_config
from resolve.paths import DATA_DIR
from resolve.run import quiet_tau2
from resolve.taskforge.pool import TEMPLATES, TaskforgeConfig, write_pool

logger = logging.getLogger(__name__)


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
    config = load_config(args.config, TaskforgeConfig)
    name = f"{args.domain}_synth_s{args.seed}.jsonl"
    out = args.out or DATA_DIR / "processed" / "tasks" / name
    manifest = write_pool(args.domain, args.n, args.seed, out, config)
    logger.info("Wrote %s tasks to %s: %s", manifest["generated"], out, manifest["stats"])


if __name__ == "__main__":
    main()
