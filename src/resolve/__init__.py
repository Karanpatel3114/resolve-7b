"""Resolve-7B: an open customer-service agent that resolves requests through tools."""

import os
from pathlib import Path

# tau2-bench reads TAU2_DATA_DIR once, at import. Default it to the data fetched by
# `python -m resolve.tau2_data` (tests and Kaggle jobs set it explicitly first).
os.environ.setdefault(
    "TAU2_DATA_DIR",
    str(
        Path(os.environ.get("RESOLVE_REPO_ROOT") or Path(__file__).resolve().parents[2])
        / "data"
        / "tau2"
    ),
)

# litellm (imported by tau2-bench) otherwise downloads its model price list from
# GitHub on import. Use the bundled copy so tests and jobs never hit the network.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

__version__ = "0.1.0"
