# Resolve-7B: build plan

Each task is one commit, using the message shown. Work top to bottom with the `next-task` skill. Each milestone has its own branch and pull request. Tick a task's box in the same commit that completes it.

GPU tasks are marked **(Kaggle)** and run through `kaggle-run` (or `colab-run` as fallback), never on the Mac.

**GPU budget (about 30 free hours a week):**

| Milestones | Estimated GPU hours |
|---|---|
| M2 (baselines) | about 8 |
| M4 (SFT) | about 12 |
| M5 (rejection sampling) | about 14 |
| M6 (RL) | about 40 |
| M7 (final evaluation) | about 15 |
| M8 (GGUF) | about 3 |

That's about 90 hours over roughly 4 weeks, all free. Every job is logged in docs/gpu-ledger.md.

**Resume checkpoint:** after M7, add Resolve-7B to the resumes with its final numbers. After M10, add the live demo link.

---

## M0: Bootstrap (branch `m0-bootstrap`)
M0.1 is the repository's first commit, made directly on `main`. Create `m0-bootstrap` from `main` after it.

- [x] M0.1 `chore: add project spec, plan and Claude Code configuration`
- [x] M0.2 `build: initialize uv project with Python 3.12, ruff, mypy and pytest`
- [x] M0.3 `build: add tau2-bench as a pinned dependency with a mock-domain test`
- [x] M0.4 `chore: add env example and YAML config loading`
- [x] M0.5 `ci: add GitHub Actions workflow for checks`
- [x] M0.6 `docs: add README skeleton, MIT license and credits`

## M1: Clients, rollouts and rewards (branch `m1-foundations`)
Done when: a full conversation runs on τ²-bench's mock domain with fake models, is scored, and the metrics module computes pass^1, pass^k and confidence intervals.

- [x] M1.1 `feat(clients): add OpenAI-compatible agent and user clients with fakes`
- [x] M1.2 `feat(rollout): run a conversation in a tau2 environment and save the trajectory`
- [x] M1.3 `feat(rewards): wrap the tau2 evaluator and add documented format penalties`
- [x] M1.4 `feat(evaluate): compute pass^1, pass^k, violation and invalid-call rates with confidence intervals`
- [x] M1.5 `test(rollout): add end-to-end mock-domain tests with fake agent and user`
- [x] M1.6 `docs(decisions): record the reward design`

## M2: Models and baselines (branch `m2-baselines`)
Done when: models and the simulator are chosen and pinned, and both base models have dev, test-checkpoint, telecom and BFCL baselines.

- [x] M2.1 `docs(decisions): choose the base agent, small RL model and user simulator`
- [x] M2.2a `feat(evaluate): add a config-driven evaluation runner and vLLM launcher` (split from M2.2: over 300 lines)
- [x] M2.2 `feat(kaggle): add a job serving agent and simulator with vLLM on two T4s` **(Kaggle)**
- [x] M2.3 `feat(eval): fix the simulator config and carve the dev pool`
- [ ] M2.4 `chore(eval): record base-model results on the dev pool` **(Kaggle)**
- [ ] M2.5 `chore(eval): record the baseline checkpoint on official test splits and telecom` **(Kaggle)**
- [x] M2.6 `chore(eval): record the BFCL subset baseline` **(Kaggle)**
- [ ] M2.7 `docs(eval): record baseline results and failure analysis`

## M3: Data and synthetic tasks (branch `m3-data`)
Done when: Glaive data is filtered and converted, and thousands of validated, leakage-checked synthetic tasks exist for retail and airline.

- [x] M3.1 `feat(data): load Glaive function-calling v2 at a pinned revision`
- [x] M3.2 `feat(formats): convert conversations to the base model's tool-call template`
- [x] M3.3 `feat(data): filter Glaive conversations and write a data report`
- [x] M3.4 `feat(taskforge): add retail scenario templates`
- [x] M3.5 `feat(taskforge): compute gold actions and expected final state with validation`
- [x] M3.6 `feat(taskforge): exclude test entities and near-duplicates of test tasks`
- [x] M3.7 `feat(taskforge): add airline scenario templates`
- [x] M3.8 `chore(data): generate reproducible synthetic task pools` (regenerated in jobs instead of published, D-020)
- [x] M3.9 `test(taskforge): add property tests for gold rewards and leakage exclusion`

## M4: SFT warm-up (branch `m4-sft`)
Done when: the 7-8B and small models have SFT adapters on the Hub and dev results logged.

- [x] M4.1 `feat(train): add a QLoRA SFT entry point with prompt masking`
- [x] M4.2 `feat(kaggle): add an SFT job that logs to W&B and pushes adapters` **(Kaggle)**
- [ ] M4.3 `chore(train): run SFT on the 7-8B model and record dev results` **(Kaggle)**
- [ ] M4.4 `chore(train): run SFT on the small model for RL initialization` **(Kaggle)**
- [ ] M4.5 `docs(decisions): record SFT settings and results`

## M5: Rejection-sampling fine-tuning (branch `m5-rft`)
Done when: verified successful conversations are collected and the RFT models beat SFT on dev, or the result is documented honestly.

- [x] M5.1 `feat(rl): add a rejection-sampling job that keeps verified successes`
- [ ] M5.2 `chore(train): collect verified successes and report acceptance rates` **(Kaggle)**
- [ ] M5.3 `chore(train): fine-tune on verified successes` **(Kaggle)**
- [ ] M5.4 `chore(eval): compare base, SFT and RFT on the dev pool` **(Kaggle)**

## M6: Multi-turn RL (branch `m6-rl`)
Done when: the small model is trained with multi-turn GRPO, with reward curves, reward-hacking checks and dev results.

- [ ] M6.1 `docs(decisions): choose the RL framework after a short spike` **(Kaggle)**
- [ ] M6.2 `feat(rl): add a multi-turn GRPO loop with tau2 rewards`
- [ ] M6.3 `feat(kaggle): add an RL job with agent and simulator on separate GPUs` **(Kaggle)**
- [ ] M6.4 `chore(rl): run a pilot on a small task pool with reward-hacking checks` **(Kaggle)**
- [ ] M6.5 `chore(rl): run the main RL training` **(Kaggle)**
- [ ] M6.6 `chore(rl): repeat the best config with more seeds as quota allows` **(Kaggle)**
- [ ] M6.7 `docs(decisions): record RL settings, curves and findings`

## M7: Final evaluation (branch `m7-final-eval`)
Done when: every stage has final test-split results (run once), with telecom, BFCL, failure analysis and efficiency. **Add Resolve-7B to the resumes now.**

- [ ] M7.1 `chore(eval): run the final test-split evaluation of all stages` **(Kaggle)**
- [ ] M7.2 `chore(eval): run the telecom out-of-domain evaluation` **(Kaggle)**
- [ ] M7.3 `chore(eval): run the BFCL regression check on final models` **(Kaggle)**
- [ ] M7.4 `feat(eval): add the failure analysis and efficiency report`
- [ ] M7.5 `docs(eval): write results with confidence intervals and limitations`

## M8: Model release (branch `m8-release-models`)
Done when: GGUF files exist, quantization loss is measured, and model cards are ready.

- [ ] M8.1 `feat(kaggle): merge adapters and convert to GGUF` **(Kaggle)**
- [ ] M8.2 `chore(eval): measure quantization quality loss on dev` **(Kaggle)**
- [ ] M8.3 `docs: write the model cards`
- [ ] M8.4 `chore: publish adapters and GGUF files to the Hub as private repos`

## M9: Serving and demo (branch `m9-demo`)
Done when: the demo runs in Docker with the sandbox store, LangGraph handoff, visible tool calls and the MCP server.

- [ ] M9.1 `feat(serve): add a FastAPI service with the sandbox store and tool execution`
- [ ] M9.2 `feat(app): add a LangGraph agent loop with human handoff`
- [ ] M9.3 `feat(mcp): add an MCP server exposing resolve_request and get_policy`
- [ ] M9.4 `feat(app): add a demo UI showing policy, tool calls, outcomes and the human queue`
- [ ] M9.5 `build(app): add a Dockerfile for Hugging Face Spaces with llama.cpp`
- [ ] M9.6 `test(app): add API and handoff tests with fake models`

## M10: Ship (branch `m10-ship`)
Done when: the demo is live, the models are public, and v1.0.0 is tagged. **Add the live link to the resumes.**

- [ ] M10.1 `build: deploy the demo Space on free CPU`
- [ ] M10.2 `ci: build the image and run a smoke test`
- [ ] M10.3 `chore: make the Hub repositories public after review`
- [ ] M10.4 `docs: add results tables, architecture, demo video and limitations to README`
- [ ] M10.5 `chore: release v1.0.0 with changelog`
