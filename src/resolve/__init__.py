"""Resolve-7B: an open customer-service agent that resolves requests through tools."""

import os

# litellm (imported by tau2-bench) otherwise downloads its model price list from
# GitHub on import. Use the bundled copy so tests and jobs never hit the network.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

__version__ = "0.1.0"
