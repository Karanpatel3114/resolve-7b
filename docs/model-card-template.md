---
license: <base model license>
base_model: <base model ID>
tags: [tool-use, agents, customer-service, tau2-bench, qlora, grpo]
---

# Resolve-7B: <base model name> trained for policy-compliant customer-service resolution

## What it does
A tool-using customer-service agent. It follows a company policy, asks for missing information, confirms before actions, executes tool calls, and refuses or hands off when the policy requires it.

## Training
1. SFT warm-up on Glaive function-calling v2 (Apache 2.0), QLoRA <settings>.
2. Rejection-sampling fine-tuning on verified successful conversations from τ²-bench train-split and synthetic tasks.
3. (Small model) multi-turn GRPO with τ²-bench rewards, <settings>.

Hardware: Kaggle T4 GPUs.

## Evaluation (τ²-bench official test splits, with a fixed open user simulator <model and revision>, 4 trials per task)
| Domain | Tasks | pass^1 (95% CI) | pass^4 | Policy violations | Invalid calls |
|---|---|---|---|---|---|
| <fill from eval/results only> | | | | | |

These numbers aren't directly comparable with leaderboard entries that used other user simulators.

## Intended use and limitations
- Research and demonstration on simulated stores and airlines. Not tested with real customers or systems.
- Small test splits, so confidence intervals are wide.
- Needs human oversight for any real deployment.

## Credits
τ²-bench (MIT), Glaive function-calling v2 (Apache 2.0), and <base model> (<license>).
