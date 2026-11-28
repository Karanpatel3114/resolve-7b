# BFCL subset baseline (M2.6)

Base models, no training. 200 simple + 200 multiple Python questions from BFCL commit `6ea57973`
(seed 0), BFCL-style checker (D-021; not comparable to the public leaderboard).

| Model | Simple | Multiple | Overall | Errors |
|---|---:|---:|---:|---:|
| Qwen3-8B (AWQ, thinking off) | 0.940 | 0.930 | **0.935** | 0 |
| Qwen3-1.7B (fp16, thinking off) | 0.915 | 0.885 | **0.900** | 0 |

Job `karanpatel3114/resolve-7b-m2-bfcl` at commit `57909ba`, Kaggle 2x T4, 12.8 min session.
