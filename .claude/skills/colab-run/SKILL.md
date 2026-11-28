---
name: colab-run
description: Prepare a Google Colab notebook that runs a Resolve-7B GPU job on Colab's free GPU as a fallback when Kaggle's quota or queue is a problem. Use this when the owner mentions Colab, when Kaggle's weekly quota is low, or when a Kaggle job keeps waiting. Never run GPU work on the owner's Mac.
---

# Colab run

Colab's free tier gives limited, unguaranteed GPU access (usually one T4), sessions of up to about 12 hours, and disconnects when idle. There's no CLI, so the owner runs the notebook in the browser. With one GPU, the agent and the user simulator must share it, so use the small model and a quantized simulator.

## Steps
1. Write `colab/<job>.ipynb` mirroring the Kaggle job:
   1. `!nvidia-smi`
   2. clone the repo at a pinned commit, and install pinned dependencies
   3. read secrets with `from google.colab import userdata`
   4. mount Google Drive for checkpoints and small results
   5. run the same package entry point and config as Kaggle
   6. push adapters to the Hub (private), and copy small results to Drive
2. Commit it with `commit-step`.
3. Give the owner the link `https://colab.research.google.com/github/Karanpatel3114/resolve-7b/blob/main/colab/<job>.ipynb` and the steps: choose a T4 runtime, add Secrets once, Run all, and keep the tab open.
4. When the owner has put the small result files in `eval/results/tmp/<job>/`, continue with `run-eval`.
5. Record the platform, GPU type, run time and commit with the results.
