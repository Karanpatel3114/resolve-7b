# Resolve-7B: build spec (v1)

## Problem
Customer operations is one of the biggest uses of AI in business: retail returns and exchanges, travel changes, telecom troubleshooting, banking requests. Chatbots that only answer questions don't move the needle. The value is in agents that **resolve** requests end to end, by taking the right actions in company systems while following company policy exactly. Today that usually means paying per conversation for a large API model, sending customer data to a third party, and accepting unpredictable reliability.

**The question Resolve-7B answers:** how far can an open 7-8B model, trained with supervised fine-tuning, verified self-training and multi-turn reinforcement learning, go toward reliable, policy-compliant resolution, measured on an industry-standard agent benchmark?

## Who it's for
- Companies evaluating self-hosted agents for customer operations (retail, travel, telecom, banking).
- AI teams that need reliability (pass^k), policy compliance and cost per conversation, not just demo quality.

## What it does
1. Takes a customer conversation, the company's policy and a set of tools (look up an order, cancel it, exchange an item, modify a reservation, transfer to a human).
2. Holds a multi-turn conversation, asks for missing information, confirms before write actions, takes the actions the policy allows, and refuses or hands off when it should.
3. Is evaluated by the final state of the company's database and the required actions, the same way τ²-bench grades frontier models.

## Training stages
1. **SFT warm-up (7-8B, QLoRA):** general multi-turn tool calling from Glaive function-calling v2 (Apache 2.0), in the base model's own tool-call format.
2. **Rejection-sampling fine-tuning:** the model practices on official train tasks and our synthetic taskforge tasks against an open simulated customer. Only conversations that τ²-bench scores as fully successful are kept and trained on.
3. **Multi-turn RL (GRPO):** groups of conversations per task, rewarded by τ²-bench's evaluator (database state and required actions), with small penalties for invalid tool calls and runaway conversations. Run on a smaller model (1.5-4B) so the agent and simulator fit on free GPUs. 7-8B RL is a stretch goal.

## Systems compared (same simulator, same seeds, same tasks)
1. The base 7-8B model and the base small model (zero-shot).
2. Each stage: SFT, rejection-sampling fine-tuning, RL.
3. The quantized small RL model used in the demo.

## Architecture
```
 Mac: Claude Code · git · tests · taskforge (synthetic tasks) · scoring and analysis
   │ kaggle CLI                                   │ push repo
   ▼                                              ▼
 Kaggle (2× T4, free)                             GitHub (code, small results)
   GPU 0: agent (vLLM serving, or QLoRA / GRPO training)
   GPU 1: open user simulator (vLLM)
   τ²-bench environments (retail, airline, telecom) → rewards, trajectories
   │ adapters, GGUF                    │ metrics, compressed trajectories
   ▼                                   ▼
 Hugging Face Hub (models, task pools)   Weights & Biases (runs)
   │
   ▼
 Hugging Face Space (free CPU): FastAPI + LangGraph demo with human handoff + MCP server,
 small RL model as GGUF via llama.cpp, acting on a sandboxed copy of the synthetic store
```

## Stack
| Layer | Choice |
|---|---|
| Language | Python 3.12 with uv |
| Environment and benchmark | τ²-bench (MIT), pinned commit, Gymnasium interface and official splits |
| SFT | transformers, PEFT (LoRA), TRL `SFTTrainer`, bitsandbytes 4-bit (QLoRA), fp16 on T4; Unsloth if memory requires it |
| RL | GRPO with multi-turn rollouts: OpenPipe ART (Apache 2.0) or TRL with a custom rollout loop, chosen in M6.1 |
| Serving | vLLM OpenAI-compatible server (evaluation); llama.cpp GGUF (demo) |
| Tracking | Weights & Biases (free tier); Hugging Face Hub for models and task pools |
| App | FastAPI, LangGraph (agent loop with human handoff), MCP Python SDK, Docker |
| Quality | pytest, Hypothesis, ruff, mypy, GitHub Actions |

## Design principles
- **Verifiable rewards only:** τ²-bench's evaluator decides success. No LLM judges.
- **A fair fight:** one fixed open simulator, the same seeds and tasks for every system, and failures counted as failures.
- **Leakage-proof:** test tasks never touch training, tuning or task generation, enforced by code, tests and the experiment auditor.
- **Clean licenses:** MIT and Apache 2.0 inputs only, and no closed-model outputs anywhere.
- **No laptop compute:** every GPU job runs on Kaggle or Colab.

## Non-goals
- Not a real deployment: no real customers, real systems or real money.
- Not a leaderboard claim: absolute numbers aren't comparable with entries that used a different simulator.

## Risks and mitigations
| Risk | Mitigation |
|---|---|
| Small test splits (20-40 tasks) | Bootstrap confidence intervals, 4 trials per task, a telecom out-of-domain check, honest "within noise" language |
| Kaggle quota (about 30 GPU hours a week) | Small RL model, short pilot runs, checkpoints, a GPU-hour budget per milestone, Colab fallback |
| Simulator quality on free GPUs | A fixed, documented simulator; a simulator-error category in failure analysis; a threshold that flags unreliable runs |
| Reward hacking in RL | Penalties for loops and invalid calls; the auditor checks reward against dev success; failure analysis |
| RL instability | Pilot runs, KL tracking, rejection-sampling fine-tuning as a strong fallback result |
| Overclaiming | Every number goes through the experiment auditor before the README |
