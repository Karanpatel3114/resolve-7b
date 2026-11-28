"""Fetch tau2-bench's domain data at the same commit as the pinned package.

tau2-bench ships its domain databases, policies and task files in the repo's
``data/`` folder, not in the Python package. This module downloads only the
files Resolve-7B needs (no voice or audio files) into a gitignored folder and
points ``TAU2_DATA_DIR`` at it. The commit must match the one in pyproject.toml.

Usage: ``uv run python -m resolve.tau2_data`` (light, runs on the Mac).
"""

from __future__ import annotations

import logging
import urllib.request
from pathlib import Path

from resolve.paths import DATA_DIR

logger = logging.getLogger(__name__)

TAU2_COMMIT = "768f3d8fe8528b4f32a5096f9ed008ae50f48ead"
RAW_BASE = f"https://raw.githubusercontent.com/sierra-research/tau2-bench/{TAU2_COMMIT}/data"
DEFAULT_DATA_DIR = DATA_DIR / "tau2"
COMMIT_MARKER = "COMMIT"

# Files to fetch, grouped by folder relative to <data_dir>/tau2/.
DATA_FILES: dict[str, tuple[str, ...]] = {
    "domains/mock": (
        "db.json",
        "policy.md",
        "policy_solo.md",
        "split_tasks.json",
        "tasks.json",
        "user_db.json",
    ),
    "domains/retail": ("db.json", "policy.md", "split_tasks.json", "tasks.json"),
    "domains/airline": ("db.json", "policy.md", "split_tasks.json", "tasks.json"),
    "domains/telecom": (
        "db.toml",
        "user_db.toml",
        "main_policy.md",
        "main_policy_solo.md",
        "tech_support_manual.md",
        "tech_support_workflow.md",
        "tech_support_workflow_solo.md",
        "split_tasks.json",
        "tasks.json",
    ),
    # The English language pack: prompt text (greeting, personas) the user simulator loads.
    "multilingual/en": (
        "pack.yaml",
        "airline_metadata_en.json",
        "retail_metadata_en.json",
        "retail_tasks_en.json",
        "telecom_metadata_en.json",
        "telecom_tasks_en.json",
    ),
}


def domain_dir(data_dir: Path, domain: str) -> Path:
    """Return the folder tau2 reads for ``domain`` under ``data_dir``."""
    return data_dir / "tau2" / "domains" / domain


class StaleDataError(RuntimeError):
    """``data_dir`` holds data from a different tau2-bench commit than the pinned one."""


def check_commit(data_dir: Path) -> None:
    """Raise if ``data_dir`` was fetched at a commit other than ``TAU2_COMMIT``."""
    marker = data_dir / COMMIT_MARKER
    if marker.exists() and marker.read_text().strip() != TAU2_COMMIT:
        raise StaleDataError(
            f"{data_dir} holds tau2-bench data from {marker.read_text().strip()}, "
            f"but the package is pinned at {TAU2_COMMIT}. Delete the folder and fetch again."
        )


def fetch(data_dir: Path = DEFAULT_DATA_DIR, groups: tuple[str, ...] | None = None) -> None:
    """Download the selected ``DATA_FILES`` groups at ``TAU2_COMMIT``, skipping complete files.

    Each file is written to a ``.part`` file first and renamed when complete, so an
    interrupted download never leaves a truncated file behind.
    """
    check_commit(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / COMMIT_MARKER).write_text(TAU2_COMMIT + "\n")
    for group in groups or tuple(DATA_FILES):
        target = data_dir / "tau2" / group
        target.mkdir(parents=True, exist_ok=True)
        for name in DATA_FILES[group]:
            path = target / name
            if path.exists():
                continue
            url = f"{RAW_BASE}/tau2/{group}/{name}"
            logger.info("Downloading %s", url)
            partial = path.with_name(path.name + ".part")
            with urllib.request.urlopen(url, timeout=60) as response:
                partial.write_bytes(response.read())
            partial.replace(path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    fetch()
