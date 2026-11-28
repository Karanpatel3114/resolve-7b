---
name: model-release
description: Release Resolve-7B's trained models by merging LoRA adapters, quantizing to GGUF on Kaggle, measuring any quality lost to quantization, and publishing adapters and GGUF files to the Hugging Face Hub with honest model cards that credit τ²-bench, Glaive and the base models. Use this when the plan reaches packaging or release, or the owner says "publish the model", "push to Hugging Face", "make the GGUF" or "model card".
---

# Model release

## Steps
1. Confirm which checkpoints to release (the best 7-8B SFT/RFT model and the RL-trained small model), each chosen by dev results, not test.
2. On Kaggle through `kaggle-run`:
   - merge each adapter into its base model in fp16
   - convert it with llama.cpp's `convert_hf_to_gguf.py`
   - quantize it with `llama-quantize` (Q4_K_M for the demo, Q8_0 for comparison)
3. Evaluate the quantized small model on the dev pool with the same simulator, so the quality lost to quantization is measured and reported.
4. Fill in `docs/model-card-template.md` for each model:
   - base model and license (with its notices)
   - training stages and data (Glaive v2 Apache 2.0, τ²-bench MIT, our synthetic tasks)
   - evaluation with confidence intervals and the simulator used
   - intended use and limitations, and how to run it with vLLM and llama.cpp
5. Show the owner the cards and repo names. Upload them as private repos first, then make them public only at the release milestone after the owner's final OK. Record the Hub revisions in config and docs/decisions.md.
