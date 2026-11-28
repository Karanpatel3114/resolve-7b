---
paths:
  - "src/resolve/serve/**"
  - "app/**"
---
# Serving and demo rules

- Evaluation serving uses vLLM's OpenAI-compatible server on Kaggle, with tool-call parsing matched to the base model.
- The public demo must run for free:
  - The always-on demo uses the RL-trained small model, quantized to GGUF and served on a free CPU Space with llama.cpp.
  - The 7-8B model is shown through recorded runs and the evaluation results, not a live endpoint (no free GPU hosting is reliable).
- The LangGraph demo shows the policy, every tool call and its result, and a human-handoff path: low confidence or policy-restricted requests go to a "human queue" view.
- The demo's tools act only on a sandboxed copy of τ²-bench's synthetic database, reset for each visitor. It has no real systems and no real money.
- The MCP server exposes `resolve_request` and `get_policy` for the sandbox domain only.
- Limit message length, conversation length and requests per minute (values in config). Never log full conversations from the public demo; log counts, timings and outcomes.
- Show a clear notice: "Demo agent on a simulated store. Not a real customer-service system."
