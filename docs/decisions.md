# Decision log

One entry per choice with real alternatives. Newest at the bottom. Format: context, decision, alternatives, consequences.

## D-001: τ²-bench as the environment and benchmark
- **Decision:** use τ²-bench (MIT): realistic policies, tools and databases, verifiable grading by final state, official train/test splits, and a Gymnasium interface for RL.
- **Alternatives:** building our own simulator (no external credibility); web-agent benchmarks (too heavy for free GPUs).
- **Consequences:** a recognized benchmark and verifiable rewards. Small test splits need confidence intervals.

## D-002: An open user simulator, never a closed API
- **Decision:** the simulated customer is an open, permissively licensed model we serve with vLLM, fixed for every evaluation.
- **Alternatives:** GPT or Gemini as the simulator (the default in many papers), which costs money and whose terms restrict using outputs to build models.
- **Consequences:** legally clean and free. Absolute scores aren't comparable with leaderboard entries that used other simulators.

## D-003: Three training stages
- **Decision:** SFT warm-up, then rejection-sampling fine-tuning on verified successes, then multi-turn GRPO.
- **Alternatives:** RL from the base model (unstable and slow to start); SFT only (no learning from experience).
- **Consequences:** each stage is measured separately, so the README shows what each one adds.

## D-004: Kaggle's two T4 GPUs: agent on one, simulator on the other
- **Decision:** GPU 0 runs the agent (serving or training) and GPU 1 runs the simulator, with fp16 and QLoRA (T4s have no bf16).
- **Alternatives:** Northeastern's Explorer GPUs (the owner chose not to use them); Colab (one GPU, kept as the fallback).
- **Consequences:** about 30 free GPU hours a week, so runs are budgeted per milestone.

## D-005: RL on a smaller model
- **Decision:** multi-turn RL runs on a 1.5-4B model. The 7-8B model gets SFT and rejection-sampling fine-tuning. 7-8B RL is a stretch goal.
- **Consequences:** RL fits free GPUs alongside the simulator. The README reports both models honestly.

## D-006: Synthetic tasks from deterministic templates
- **Decision:** taskforge builds tasks from the domain databases and policies, with gold actions validated by τ²-bench's evaluator, and with leakage exclusion against the test split.
- **Alternatives:** LLM-written tasks (harder to verify, and a leakage risk).
- **Consequences:** thousands of verifiable tasks with no licensing questions.

## D-007: The demo runs the small RL model on CPU
- **Decision:** a free Hugging Face CPU Space runs the small model as a Q4 GGUF with llama.cpp. The 7-8B results are shown through evaluation and recorded runs.
- **Consequences:** an always-on, free demo with honest latency.

## D-008: Weights & Biases for run tracking
- **Decision:** the free tier logs configs, commits, reward curves and dev metrics. Small result files are also committed to the repo.

## D-009: One commit per task, one pull request per milestone
- **Decision:** the same git practice as JoinPilot and SentinelDesk.

## D-010: Free compute only (Kaggle T4s, with free Colab as fallback)
- **Context:** a plan to use Colab A100s through a Google AI Pro subscription was dropped, because the subscription couldn't be verified.
- **Decision:** all GPU work runs on Kaggle's free T4s, with free Colab as the fallback. The 7-8B model gets SFT and rejection-sampling fine-tuning. Multi-turn RL runs on the small model (D-005). No paid compute of any kind.
- **Consequences:** about 90 GPU hours over about 4 weeks, tracked in docs/gpu-ledger.md. If free A100 access appears later, 7-8B RL can be added as an extra milestone without changing anything else.

## D-011: Pin τ²-bench at commit 768f3d8 and fetch its data separately
- **Context:** τ²-bench's Python package doesn't include its `data/` folder (databases, policies, tasks), and reads `TAU2_DATA_DIR` at import time.
- **Decision:** pin the package by git commit in `pyproject.toml` (`[tool.uv.sources]`), download only the four domains we use (no voice or audio files, about 37 MB) at the same commit with `resolve.tau2_data`, and vendor only the mock domain as a test fixture.
- **Alternatives:** a git submodule (pulls about 900 MB of results and audio); copying the data into the repo (bloats git and risks drifting from the package).
- **Consequences:** one commit hash controls both code and data, and a test checks they match. Kaggle jobs run the same fetch step.

## D-012: Keep litellm at τ²-bench's pinned version despite Dependabot alerts
- **Context:** GitHub reports 19 advisories against litellm 1.82.6 (pulled in by τ²-bench, which caps it below 1.82.7). Every advisory is in the LiteLLM **proxy server** (auth bypass, SQL injection in proxy key checks, proxy MCP/SSO/prompt endpoints, proxy SSRF).
- **Decision:** keep the version τ²-bench pins. Resolve-7B only calls the litellm client (`completion`) against our own vLLM server, never runs the litellm proxy, and never exposes litellm in the demo (which uses llama.cpp behind FastAPI).
- **Alternatives:** overriding the pin to a patched release (risks changing τ²-bench's agent and user-simulator behaviour, the thing we measure with); vendoring a patched τ²-bench (drifts from the official benchmark).
- **Consequences:** the alerts stay open and visible on GitHub. Revisit whenever τ²-bench raises its cap, and never add the litellm proxy to this project.

## D-013: Reward design: τ²-bench's deterministic checks, no LLM judge, small training penalties
- **Context:** at the pinned commit, τ²-bench's default scoring has two LLM-judged parts: 112 of 114 retail tasks include `NL_ASSERTION` (natural-language assertions graded by an LLM) in their reward basis, and the "communicate" check defaults to a semantic LLM judge. Our rules forbid LLM-judge rewards and closed-model calls.
- **Decision:**
  - **Task reward (what evaluation reports):** τ²-bench's own `evaluate_simulation`, run over the task with `NL_ASSERTION` removed from its reward basis, using τ²-bench's original **substring** communicate scorer. It is the product of the remaining checks: final database state (DB), environment assertions, required actions (when the task lists them), and required facts said to the user. Premature endings (step limit, errors, timeouts) score 0, as in τ²-bench. Each result records what was excluded (`excluded_basis`).
  - **Training reward (RL only):** task reward minus small penalties from `configs/rewards/default.yaml`: 0.05 per tool call the environment rejected (capped at 0.2), and 0.1 for hitting the step or error limit. Evaluation never uses these.
  - **Policy violations (metric, not reward):** a write the reference solution doesn't contain, or no write at all when one was required and the database ended wrong.
- **Alternatives:** τ²-bench's full default scoring (needs an LLM judge, usually a closed API model); an open-model judge (still an LLM judge, noisy and gameable); DB-only scoring (ignores airline's required-communication facts); larger shaping terms such as per-step rewards (invite reward hacking and drift from the benchmark's definition of success).
- **Consequences:** every reward is deterministic, free, and reproducible from a saved trajectory. Retail scores measure database correctness but not the NL-assertion parts τ²-bench's default includes, so our retail numbers are **not** comparable to leaderboard retail numbers (already true because of the open simulator); the README says so. The penalties are small enough that a successful conversation always outscores any failed one (minimum success 1 − 0.2 − 0.1 = 0.7 > 0).
