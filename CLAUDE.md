# Resolve-7B

Project memory for Claude Code. Read this at the start of every session.

## What we are building (plain language first)

Resolve-7B is an open customer-service agent that **does the work, not just the talking**. It reads a company's policy, talks with a customer, looks things up, and takes real actions through tools: cancelling an order, processing an exchange, changing a flight. It refuses or hands off to a human when the policy says no. It learns the way a new employee would: by practicing thousands of simulated conversations, and being rewarded only when the final result in the company's database is exactly right.

Technically: we fine-tune an open 7-8B model with QLoRA on tool-calling conversations, add our own verified successful conversations (rejection-sampling fine-tuning), then train with multi-turn reinforcement learning (GRPO) using τ²-bench's verifiable rewards. We evaluate on τ²-bench's official held-out test tasks (retail, airline, and telecom as an unseen domain) with pass^1 and pass^k, and we serve the model with vLLM behind FastAPI, a LangGraph demo with human handoff, and an MCP server.

Owner: Karan Patel. Portfolio flagship for AI engineering and ML engineering roles across industries that run customer operations (retail, travel, telecom, banking).

**Compute rule:** the owner's MacBook orchestrates everything (Claude Code, git, unit tests, light scripts, data generation, reading results). **Every GPU job runs on Kaggle** (default) or Google Colab (fallback): training, model inference, vLLM serving for evaluation, and rollouts. Never run a model on the Mac.

**Cost rule: this project costs nothing.** Use only free Kaggle GPUs and free Colab. Never buy Colab compute units, start Pay As You Go, or upgrade any plan. Track every GPU job in docs/gpu-ledger.md (.claude/rules/compute-and-quota.md).

- Spec: @docs/SPEC.md
- Plan and task list: docs/PLAN.md (read it at the start of each session)
- Data, splits and licenses: docs/data.md
- Evaluation plan: docs/eval-plan.md
- Decision log: docs/decisions.md
- Owner's workflow (accounts, Kaggle, Colab): docs/WORKFLOW.md
- GPU hours ledger: docs/gpu-ledger.md

## How to work here

1. Work on one task at a time from docs/PLAN.md, in order. Use the `next-task` skill.
2. Plan before you code: say which files change, which tests you add, **where it runs (Mac or Kaggle)**, the estimated GPU hours, and the commit message. For tasks that touch splits, rewards, the user simulator, training configs or the test set, wait for the owner's OK.
3. Explain every change in plain language first, then the technical detail. The owner must be able to explain every design choice in an interview.
4. Keep it simple: the smallest change that completes the task.
5. One task = one commit. Run the `verify` skill before every commit, then `commit-step`.
6. Record every choice that had real alternatives (base model, user simulator, RL framework, reward design, hyperparameters) in docs/decisions.md.
7. If a task looks bigger than about 300 changed lines, propose a split in PLAN.md first.

## Non-negotiables

- **Licenses:** only permissively licensed inputs. τ²-bench is MIT, the Glaive function-calling v2 data is Apache 2.0, and the base and simulator models must be Apache 2.0 or MIT (check each model card). Credit all of them (docs/data.md).
- **No closed-model outputs in training:** no Gemini, OpenAI or other API model is used as a teacher, judge, user simulator or data generator. The user simulator is an open model we run ourselves.
- **Test tasks are sacred:** τ²-bench's official test split is never used for training, prompt tuning, synthetic-task generation or few-shot examples. It is run only at checkpoints and in the final evaluation (see .claude/rules/evaluation.md).
- **Same simulator for everyone:** every system is evaluated with the same user-simulator model, prompt, temperature and seeds. Results are not compared directly with leaderboard numbers that used a different simulator.
- **Rewards are verifiable:** rewards come from τ²-bench's own evaluation (final database state and required actions), plus documented format penalties. No LLM-as-judge rewards.
- **Secrets** (Hugging Face, Weights & Biases, kaggle.json) never enter the repo. No weights, adapters or raw data in git.
- **Tests** run offline on the Mac with fixtures and fake clients, in under 60 seconds.

## Repo map

```
src/resolve/      Python package: data, taskforge, formats, clients, rollout, rewards, train, rl, evaluate, serve
tests/            pytest, one test file per module
configs/          YAML configs for SFT, RL, simulator and evaluation runs
kaggle/           Kaggle job folders (notebook plus kernel-metadata.json), pushed with the Kaggle CLI
colab/            Colab notebooks for the same jobs (fallback)
app/              FastAPI service, LangGraph demo with human handoff, MCP server, Dockerfile
eval/             results/ written by the run-eval skill
docs/             spec, plan, data, eval plan, decisions, workflow, model card template, notes
.claude/          rules, skills, subagents, settings
```

## Commands

Fill these in during M0 and keep them accurate.

- Setup: `uv sync`
- Fetch tau2-bench domain data (Mac, light, pinned commit): `uv run python -m resolve.tau2_data`
- Checks: `uv run ruff check . && uv run ruff format --check . && uv run mypy src/resolve && uv run pytest -q`
- Generate synthetic tasks (Mac, light): `uv run python -m resolve.taskforge --domain retail --n 2000 --seed 1`
- Push a Kaggle job: `kaggle kernels push -p kaggle/<job>`
- Check a Kaggle job: `kaggle kernels status <user>/<slug>`
- Download outputs: `kaggle kernels output <user>/<slug> -p eval/results/tmp/<job>`
- Score downloaded trajectories: `uv run python -m resolve.evaluate --run eval/results/tmp/<job>`

## Git

Small conventional commits, one per task, checks green, the owner approves each commit, push after every commit, one branch and pull request per milestone, merge without squashing, never force-push or rewrite history, no Co-Authored-By trailers (.claude/rules/git-commits.md).

## Skills and subagents

- Skills: `next-task`, `verify`, `commit-step`, `kaggle-run`, `colab-run`, `taskforge`, `run-eval`, `failure-analysis`, `model-release`.
- Subagents: `code-reviewer` (before each milestone pull request), `test-writer` (new modules), `experiment-auditor` (before every training run and after every evaluation), `trajectory-analyst` (reads failed conversations and classifies why they failed).
