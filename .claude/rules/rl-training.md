---
paths:
  - "src/resolve/train/**"
  - "src/resolve/rl/**"
  - "src/resolve/rollout/**"
  - "src/resolve/rewards/**"
  - "configs/**"
  - "kaggle/**"
  - "colab/**"
---
# Training and RL rules

## Where it runs
- Only on Kaggle (default, through `kaggle-run`) or Colab (fallback, through `colab-run`). Never on the Mac.
- Kaggle gives two T4 GPUs (16 GB each, no bf16): use fp16 and 4-bit NF4 QLoRA with bitsandbytes. Record `nvidia-smi` output at the start of every job.
- Default layout: GPU 0 serves or trains the agent, GPU 1 serves the user simulator with vLLM.
- Every job fits one session (12 hours at most), saves checkpoints to Kaggle output, and can resume.

## Stages
1. **SFT warm-up (7-8B, QLoRA):** a filtered subset of Glaive function-calling v2, converted to the base model's own tool-call chat template. Train only on assistant turns (mask everything else).
2. **Rejection-sampling fine-tuning:** run the agent on train-split and synthetic tasks with the open user simulator, and keep only conversations with reward 1. Fine-tune on those verified successes.
3. **Multi-turn RL (GRPO):** groups of rollouts per task, with the reward from τ²-bench's own evaluation (database state and required actions), plus small documented penalties for invalid tool calls and runaway conversations. RL runs on the smaller model (1.5-4B) because the agent and simulator must fit on free GPUs together. RL on the 7-8B model is a stretch goal only.

## Discipline
- Every run has a config with base model ID and revision, data sources and revisions, task pool, seed, LoRA settings, learning rate, batch or group sizes, max turns, max tokens and the simulator config. The run name encodes the config and seed.
- Select hyperparameters on a **dev pool** carved from the train split and synthetic tasks, never on the test split.
- Log every run to Weights & Biases with the git commit, reward curves, success rate, average turns, invalid-call rate and KL divergence where available.
- Push adapters and checkpoints to the Hugging Face Hub (private until release) from inside the job.
- Run the `experiment-auditor` subagent before the first real run of each stage and before final runs.
- Report fine-tuned results as the mean and range over 3 seeds where compute allows. If only one seed fits, say so.
