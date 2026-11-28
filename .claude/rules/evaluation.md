# Evaluation rules

The goal is results a skeptical agent researcher would trust.

- **Splits:** τ²-bench's official splits. Use retail (train 74 / test 40) and airline (train 30 / test 20) for training and testing. Telecom is out-of-domain: it's never used for training. The test split is used only at milestone checkpoints and the final run, and never for tuning.
- **Same conditions:** every system is evaluated with the same user-simulator model, revision, prompt, temperature and seeds, the same max turns, and the same τ²-bench version (pinned commit).
- **Metrics:** pass^1 (average success over trials) and pass^k (success on all k trials, k = 4), per domain. Also report policy-violation rate, invalid-tool-call rate, average turns, and transfer-to-human rate.
- **Failures count:** crashes, timeouts, invalid tool calls and runaway conversations count as failures, never as skipped.
- **Uncertainty:** test splits are small (20-40 tasks), so always report the number of tasks and trials and 95% bootstrap confidence intervals over tasks. Say plainly when a difference is within noise.
- **No leaderboard mixing:** public leaderboard numbers use different user simulators, so they aren't directly comparable. Show them only as context, clearly labeled. If a result is ever submitted, it goes in the leaderboard's domain-specific-training category.
- **General ability check:** run a fixed subset of the Berkeley Function Calling Leaderboard (Apache 2.0) before and after training, to show general tool calling didn't regress.
- **Results files:** every run writes `eval/results/<date>-<shorthash>-<split>/` with `metrics.json`, `metrics.md`, the trajectories (compressed) and the exact configs, model revisions and simulator settings.
- **Honest write-up:** the README shows every stage (base, SFT, rejection sampling, RL) next to the others, the main failure types (from `failure-analysis`), and the limitations: small test sets, a simulated user, and a smaller model for RL.
