---
name: taskforge
description: Generate, validate and filter synthetic τ²-bench training tasks (new customer requests built from a domain's database and policy, each with a gold action sequence and expected final state) so RL and rejection sampling have thousands of tasks, without ever touching the test split. Use this for any work in src/resolve/taskforge, whenever the owner asks for more training tasks or data, or when the RL task pool is too small.
---

# Taskforge: synthetic training tasks

τ²-bench's train splits are small (74 retail, 30 airline), so we generate more tasks of the same kind from the domains' synthetic databases and policies.

## How a task is made (deterministic, no LLM needed)
1. **Pick a scenario template** for a domain intent, such as "cancel a pending order", "exchange an item for a different variant", "return delivered items to the original payment method", "change a flight within policy", or "refuse an out-of-policy request". Templates live in `src/resolve/taskforge/templates/` with tests.
2. **Sample real entities** from the domain database (users, orders, items, reservations) that satisfy the template's preconditions.
3. **Write the gold action sequence** the policy requires, and compute the expected final database state by executing those actions in τ²-bench's environment.
4. **Render the user instructions** (the simulated customer's goal, persona and constraints) from the template. Include tricky variants: missing information, a mind change partway through, or a request the policy forbids.
5. **Validate:** the gold actions execute without errors, the final state differs from the start where expected, and τ²-bench's evaluator gives the gold sequence a reward of 1.

## Leakage protection (mandatory)
- Never read, copy or paraphrase test-split tasks. Templates are written from the policy documents and the train split only.
- Exclude every user ID, order ID and reservation ID that appears in any test-split task.
- Run the near-duplicate check (`uv run python -m resolve.taskforge.dedupe`) against the test split's instructions, and drop anything above the similarity threshold in config.
- Record the generator version, seed, templates used and the dedupe report with every task file.

## Interface
```
uv run python -m resolve.taskforge --domain retail --n 2000 --seed 1 --out data/processed/tasks/retail_synth_s1.jsonl
```
This runs on the Mac (no model calls). Task files are small and can be pushed to a private Hugging Face dataset repo for Kaggle jobs.
