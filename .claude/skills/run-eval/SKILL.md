---
name: run-eval
description: Evaluate Resolve-7B systems (base, SFT, rejection-sampling and RL checkpoints, plus the small RL model) on τ²-bench with the fixed open user simulator, computing pass^1, pass^k, policy-violation and invalid-call rates with confidence intervals, plus the BFCL regression check. Results are saved with date and commit and compared with the previous run. Use this after any training stage, before updating README numbers, and whenever the owner asks how good the agent is. The test split runs only at checkpoints or when the owner says "final run".
---

# Run evaluation

The plan is in docs/eval-plan.md. The rules are in `.claude/rules/evaluation.md`.

## Steps
1. Make sure the working tree is committed, so results map to one commit hash.
2. Choose the pool:
   - `dev` (held back from train and synthetic tasks) by default
   - `test` (official split) only at milestone checkpoints or when the owner says "final run"
   - `telecom` for the out-of-domain check at checkpoints
3. Prepare a Kaggle evaluation job through `kaggle-run`:
   - the agent checkpoint is served by vLLM on GPU 0, and the fixed user simulator on GPU 1
   - k = 4 trials per task, with seeds and max turns from `configs/eval.yaml`
4. Download the trajectories and score them on the Mac: `uv run python -m resolve.evaluate --run eval/results/tmp/<job>`. This writes `eval/results/<YYYY-MM-DD>-<shorthash>-<pool>/` with `metrics.json`, `metrics.md`, compressed trajectories and the exact configs.
5. Run the BFCL subset check at checkpoints to confirm general tool calling didn't regress.
6. Ask the `experiment-auditor` subagent to review the run. Then run the `failure-analysis` skill on the failed conversations.
7. Summarize for the owner in plain language:
   - pass^1 and pass^4 per domain, with confidence intervals and task counts
   - how each training stage moved the numbers
   - the top failure types
   - whether differences are real or within noise
8. Commit the small result files with `commit-step`. Update the README only from these files, citing date and commit.

## Never
- Tune anything on the test split, or change the simulator between systems.
- Drop crashed or timed-out conversations from the denominator.
- Compare directly with leaderboard numbers that used a different simulator.
