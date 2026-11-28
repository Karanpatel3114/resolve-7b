---
paths:
  - "src/**/*.py"
  - "tests/**/*.py"
  - "app/**/*.py"
---
# Python rules

- Python 3.12 with uv. Type hints everywhere. mypy passes on `src/resolve`. ruff for lint and format.
- Pydantic v2 models for configs, task specs, trajectories, rewards and every API input and output.
- Configs are YAML in `configs/`, loaded into Pydantic models. No hyperparameters, thresholds or model IDs inline.
- `pathlib` for paths; the logging module, never `print`, in package code.
- Heavy imports (torch, transformers, peft, trl, unsloth, vllm, art) happen only inside GPU entry points, so unit tests and the Mac never load them.
- One agent interface: every system (base, SFT, rejection-sampling, RL) is called through the same OpenAI-compatible client and scored by the same evaluation code.
- τ²-bench is a pinned dependency (a git commit in `pyproject.toml`), never a copied folder. Use its own task, environment and evaluation APIs rather than reimplementing them.

## Tests
- pytest, one file per module, offline, with tiny fixtures and `FakeAgent` / `FakeUser` clients.
- Never download models or start vLLM in unit tests. τ²-bench's mock domain is fine for integration tests on the Mac.
- The whole suite runs in under 60 seconds.
