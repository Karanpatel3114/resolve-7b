"""Repository paths, defined once.

Resolve-7B always runs from a clone with ``uv sync`` (on the Mac and in Kaggle
jobs), so the repo root is two levels above this package. ``RESOLVE_REPO_ROOT``
overrides it for unusual layouts.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(os.environ.get("RESOLVE_REPO_ROOT") or Path(__file__).resolve().parents[2])
CONFIG_DIR = REPO_ROOT / "configs"
DATA_DIR = REPO_ROOT / "data"
