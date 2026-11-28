# AGENTS.md

Instructions for AI coding agents (Codex, Cursor, Copilot and others) working on Resolve-7B.

CLAUDE.md is the single source of truth. Read it and `.claude/rules/` before changing code. The essentials:

- One task at a time from `docs/PLAN.md`. One task = one small conventional commit with passing checks.
- GPU work runs on Kaggle or Colab, never on the owner's laptop.
- τ²-bench's official test split is never used for training, tuning or synthetic data.
- No outputs from closed API models (Gemini, OpenAI and others) are used anywhere in training or simulation.
- Every system is evaluated with the same open user simulator, prompt and seeds.
- No secrets, weights, adapters or raw data in git. Credit τ²-bench (MIT), Glaive function-calling v2 (Apache 2.0) and the base models.
