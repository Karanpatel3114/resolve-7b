# Compute and quota rules

All GPU work is free: Kaggle (about 30 GPU hours a week on two T4s, sessions up to 12 hours) as the default, and free Colab as the fallback. The weekly Kaggle quota is the real budget, so treat it carefully.

## Before any GPU job
1. Check the remaining weekly Kaggle quota (the owner checks Kaggle → Settings, or the quota shown when starting a session).
2. Estimate the job's GPU hours and show the owner the quota left afterwards. Get a clear yes.
3. If a job would take more than about a third of the remaining weekly quota, propose a smaller version first, for example fewer tasks, shorter conversations or a smaller sample.

## During and after
- Stop sessions as soon as a job ends. Idle Kaggle sessions still use quota.
- Checkpoint to the Hugging Face Hub every 30-60 minutes so a stopped run loses little.
- After every job, add a line to docs/gpu-ledger.md: date, task, platform and GPU, hours, quota left, result and commit.

## Never
- Buy Colab compute units, start Pay As You Go, or upgrade to Colab Pro or Pro+. If the weekly quota runs out, wait for it to reset or use free Colab.
- Run GPU work on the owner's Mac.
