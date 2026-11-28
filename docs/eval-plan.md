# Evaluation plan

## Questions this evaluation answers
1. How much does each stage (SFT, rejection-sampling fine-tuning, RL) improve task success and reliability over the base model?
2. Does training reduce policy violations and invalid tool calls?
3. Does it generalize to an unseen domain (telecom)?
4. Does general tool calling (BFCL) stay intact?
5. What does a resolved conversation cost and how long does it take, self-hosted?

These are questions, not promised results. The README reports what the data shows.

## Protocol
- **Benchmark:** τ²-bench at a pinned commit, official test splits for retail and airline, and telecom as out-of-domain.
- **User simulator:** one open model, revision, prompt, temperature and set of seeds, identical for every system (configs/eval.yaml).
- **Trials:** k = 4 per task. **Max turns:** from config, the same for all systems.
- **Systems:**
  - base 7-8B, 7-8B + SFT, 7-8B + SFT + RFT
  - base small, small + SFT (+ RFT), small + RL
  - the quantized small RL model

## Metrics
- **pass^1:** average success over all trials.
- **pass^4:** the share of tasks solved on all 4 trials (reliability).
- **Policy-violation rate:** conversations where the agent took a forbidden action or refused an allowed one.
- **Invalid-tool-call rate:** calls that fail to parse or validate.
- **Behavior:** average turns, transfer-to-human rate, and tokens per conversation.
- **Latency:** median and p95 per conversation, with the hardware named.
- **Cost estimate:** self-hosted cost on the measured hardware, next to an API model's cost from its published per-token prices (dated). No API calls are made.
- **BFCL subset:** accuracy on a fixed sample before and after training (regression check).

## Uncertainty
- 95% bootstrap confidence intervals over tasks for pass^1 and pass^4.
- Seed mean and range for RL where the quota allows. If only one seed fits, say so.
- Differences inside the confidence intervals are reported as "within noise".

## Procedure
1. All tuning happens on the dev pool (M2.3).
2. Test-split checkpoints: the baseline (M2.5) and the final run (M7.1). Nothing is tuned between them on test.
3. Every run goes through the `experiment-auditor`, and failures go through `failure-analysis`.
4. Public leaderboard numbers appear only as labeled context, because they used different simulators.
