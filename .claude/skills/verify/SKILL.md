---
name: verify
description: Run every relevant check (lint, format, type checks and tests) for the parts of the Resolve-7B repo that changed, and report a clear pass or fail. Use this before every commit, after any code change, and whenever the owner asks "does it work", "run the tests" or "check everything".
---

# Verify

Claude Code runs a skill named `verify` right before each commit. This is that skill. All checks are light and run on the Mac.

## What to run
```
uv run ruff check .
uv run ruff format --check .
uv run mypy src/resolve
uv run pytest -q
```
If `kaggle/` changed, also check that each `kernel-metadata.json` is valid JSON with `enable_gpu` and `enable_internet` set as the job needs, and that the notebook pins library versions.

Early in M0 some tools won't exist yet. Run whatever is set up and say which checks were skipped and why.

## Rules
- Report each check as pass or fail, with key error lines.
- Never mark a failing run as passing. Never skip, delete or loosen a test to get green.
- Never run training, vLLM or model inference here. τ²-bench's mock domain with fake clients is fine.
- Finish with `VERIFY: PASS` or `VERIFY: FAIL (<which checks>)`.
