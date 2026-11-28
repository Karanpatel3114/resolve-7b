"""Shared test setup: point tau2-bench at the vendored mock-domain fixture.

tau2 reads TAU2_DATA_DIR at import time, so this runs before any test imports it.
Tests stay offline: only the tiny mock domain (MIT, from tau2-bench) is vendored.
"""

import os
from pathlib import Path

FIXTURE_DATA_DIR = Path(__file__).parent / "fixtures" / "tau2_data"
os.environ["TAU2_DATA_DIR"] = str(FIXTURE_DATA_DIR)
