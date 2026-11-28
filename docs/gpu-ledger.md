# GPU hours ledger

Every GPU job gets one line, added right after it ends (see .claude/rules/compute-and-quota.md). Everything here is free: Kaggle T4s (default) and free Colab (fallback).

## Weekly budget
- Kaggle: about 30 GPU hours a week, resetting weekly (check the exact quota in Kaggle settings).
- Planned use: about 90 GPU hours over about 4 weeks (see docs/PLAN.md).
- Never buy compute or upgrade plans.

## Jobs
| Date | Task | Platform and GPU | Hours | Weekly quota left | Result | Commit |
|---|---|---|---|---|---|---|
| 2026-11-28 | M2.2 smoke: vLLM agent + simulator, 3 retail + 3 airline train tasks, 1 trial | Kaggle, 2x T4 | 0.2 (12.3 min session) | ~29.8 (estimated; check Kaggle settings) | Pipeline works end to end: 6 conversations, 0 runner errors, 0 invalid calls; retail 2/3, airline 1/3 | `8be7f1b` |
| 2026-11-28 | M2.6 BFCL subset baseline: base 8B (AWQ) and base 1.7B, 400 questions each | Kaggle, 2x T4 | 0.2 (12.8 min session) | ~29 (estimated) | 8B 0.935, 1.7B 0.900 overall accuracy, 0 errors | `57909ba` |
| 2026-11-28 | M4.3 SFT 8B, attempt 1 (failed) | Kaggle, 2x T4 | ~1.1 | ~26 (estimated) | Failed at SFTConfig: transformers 5 renamed `warmup_ratio`/`torch_dtype`; fixed in `657e7ca` | `3cfdec4` |
| 2026-11-28 | M4.3 SFT 8B, attempt 2 (failed) | Kaggle, 2x T4 | ~0.6 | 25.6 (Kaggle settings, read while M2.4 was still running) | Failed at SFTTrainer: TRL refuses DataParallel on 2 visible GPUs; also fixed bf16 adapters (D-025); later eval steps failed fast without the adapter | `657e7ca` |
| 2026-11-28 | M2.4 dev baseline, base 8B and 1.7B (first run, superseded) | Kaggle, 2x T4 | 3.8 | ~22 (estimated) | Completed, but client timeouts cut 38/120 8B and 13/120 1.7B conversations; superseded by a re-run under D-026 | `fb9df83` |
