"""Fetch tau2-bench's domain data at the same commit as the pinned package.

tau2-bench ships its domain databases, policies and task files in the repo's
``data/`` folder, not in the Python package. This module downloads only the
files Resolve-7B needs (no voice or audio files) into a gitignored folder and
points ``TAU2_DATA_DIR`` at it. The commit must match the one in pyproject.toml.

Usage: ``uv run python -m resolve.tau2_data`` (light, runs on the Mac).
"""

from __future__ import annotations

import logging
import os
import urllib.request
from pathlib import Path

logger = logging.getLogger(__name__)

TAU2_COMMIT = "768f3d8fe8528b4f32a5096f9ed008ae50f48ead"
RAW_BASE = f"https://raw.githubusercontent.com/sierra-research/tau2-bench/{TAU2_COMMIT}/data"
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = REPO_ROOT / "data" / "tau2"

DOMAIN_FILES: dict[str, tuple[str, ...]] = {
    "mock": (
        "db.json",
        "policy.md",
        "policy_solo.md",
        "split_tasks.json",
        "tasks.json",
        "user_db.json",
    ),
    "retail": ("db.json", "policy.md", "split_tasks.json", "tasks.json"),
    "airline": ("db.json", "policy.md", "split_tasks.json", "tasks.json"),
    "telecom": (
        "db.toml",
        "user_db.toml",
        "main_policy.md",
        "main_policy_solo.md",
        "tech_support_manual.md",
        "tech_support_workflow.md",
        "tech_support_workflow_solo.md",
        "split_tasks.json",
        "tasks.json",
        "tasks_full.json",
        "tasks_small.json",
    ),
}


def domain_dir(data_dir: Path, domain: str) -> Path:
    """Return the folder tau2 reads for ``domain`` under ``data_dir``."""
    return data_dir / "tau2" / "domains" / domain


def fetch(data_dir: Path = DEFAULT_DATA_DIR, domains: tuple[str, ...] | None = None) -> None:
    """Download the selected domains' files at ``TAU2_COMMIT``, skipping existing files."""
    for domain in domains or tuple(DOMAIN_FILES):
        target = domain_dir(data_dir, domain)
        target.mkdir(parents=True, exist_ok=True)
        for name in DOMAIN_FILES[domain]:
            path = target / name
            if path.exists():
                continue
            url = f"{RAW_BASE}/tau2/domains/{domain}/{name}"
            logger.info("Downloading %s", url)
            with urllib.request.urlopen(url, timeout=60) as response:
                path.write_bytes(response.read())


def use_data_dir(data_dir: Path = DEFAULT_DATA_DIR) -> Path:
    """Point tau2 at ``data_dir``. Call this before the first ``import tau2``."""
    os.environ.setdefault("TAU2_DATA_DIR", str(data_dir))
    return Path(os.environ["TAU2_DATA_DIR"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    fetch()
