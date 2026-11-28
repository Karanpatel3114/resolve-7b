# Data and license rules

- **τ²-bench** (`sierra-research/tau2-bench`, MIT): environments, tools, policies, tasks and official splits. Install it at a pinned commit. Credit it in the README and model card, and keep its license notice if any of its files are ever redistributed.
- **Glaive function-calling v2** (`glaiveai/glaive-function-calling-v2`, Apache 2.0): general tool-calling SFT data. Pin the revision, filter and convert it in one tested module, and credit it.
- **Synthetic tasks** from our `taskforge` generator: built only from τ²-bench's domain databases and policies. They must never copy, paraphrase or target the test-split tasks (see the `taskforge` skill). We own them, and they're released under the repo's license.
- **Rejection-sampled trajectories:** produced by our own open models in τ²-bench environments, so they're allowed. Never produced by closed API models.
- **Models:** the base agent, small RL model and user simulator must each have an Apache 2.0 or MIT license, confirmed on the model card and recorded in docs/decisions.md. The released model keeps the base model's license and notices.
- **Never:** real customer data, scraped data, government data, or outputs from Gemini, OpenAI or other closed models (their terms restrict using outputs to build models).
- Raw data, trajectories and checkpoints stay out of git. Small fixtures for tests are handmade.
