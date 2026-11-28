---
name: kaggle-run
description: Package and run Resolve-7B GPU work on Kaggle's free T4 GPUs (SFT, rejection sampling, multi-turn RL, vLLM-served evaluation with the user simulator, merging and GGUF conversion) with the Kaggle CLI, then track it and download its small outputs. Use this for any job that needs a GPU, whenever the owner mentions Kaggle, training, rollouts, RL, evaluation runs or vLLM, and never run such work on the owner's Mac.
---

# Kaggle run

Kaggle offers about 30 free GPU hours a week (two T4s, 16 GB each) with sessions of up to 12 hours. Check the weekly quota in the owner's Kaggle settings before long jobs.

## One-time setup (the owner does this)
1. Verify a phone number on Kaggle (needed for GPU and internet access).
2. Create an API token (Kaggle → Settings → API → Create New Token), save it as `~/.kaggle/kaggle.json`, and run `chmod 600 ~/.kaggle/kaggle.json`.
3. Install the CLI: `uv tool install kaggle`.
4. In Kaggle → Settings → Secrets, add `HF_TOKEN` and `WANDB_API_KEY`.

## Each job
1. Each job has a folder `kaggle/<job>/` with a notebook (or script) and `kernel-metadata.json`, with `"enable_gpu": "true"`, `"enable_internet": "true"` and `"is_private": "true"`. Choose the two-T4 accelerator.
2. The notebook:
   1. records `nvidia-smi`
   2. clones this public repo at a pinned commit
   3. installs pinned dependencies (including τ²-bench at its pinned commit)
   4. reads secrets with `kaggle_secrets.UserSecretsClient`
   5. runs one package entry point, for example `python -m resolve.train.sft --config configs/sft_7b.yaml --seed 1`
3. For rollout and evaluation jobs, start two vLLM OpenAI-compatible servers: the agent on GPU 0 and the user simulator on GPU 1 (`CUDA_VISIBLE_DEVICES`), each with the dtype, max model length and memory fraction from config. Wait for their health checks before starting rollouts.
4. Show the owner the job, config, estimated GPU hours and pinned commit. Push only after a yes: `kaggle kernels push -p kaggle/<job>`.
5. Track it with `kaggle kernels status <user>/<slug>`, polling every few minutes at most.
6. Download outputs: `kaggle kernels output <user>/<slug> -p eval/results/tmp/<job>`. Keep only small files (metrics, compressed trajectories, logs). Weights stay on the Hugging Face Hub.
7. Record the job slug, GPU type, run time and commit with the results, add a line to docs/gpu-ledger.md with the weekly quota left, and log training runs in docs/decisions.md.

## Rules
- Never put secrets in notebooks, metadata or logs.
- Save checkpoints to Kaggle output so a stopped run can resume.
- If a job fails, read the log, explain the cause in plain language, fix it as its own commit, then rerun.
- If the weekly quota is low, stop and propose a smaller run or Colab.
