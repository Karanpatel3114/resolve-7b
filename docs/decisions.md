# Decision log

One entry per choice with real alternatives. Newest at the bottom. Format: context, decision, alternatives, consequences.

## D-001: τ²-bench as the environment and benchmark
- **Decision:** use τ²-bench (MIT): realistic policies, tools and databases, verifiable grading by final state, official train/test splits, and a Gymnasium interface for RL.
- **Alternatives:** building our own simulator (no external credibility); web-agent benchmarks (too heavy for free GPUs).
- **Consequences:** a recognized benchmark and verifiable rewards. Small test splits need confidence intervals.

## D-002: An open user simulator, never a closed API
- **Decision:** the simulated customer is an open, permissively licensed model we serve with vLLM, fixed for every evaluation.
- **Alternatives:** GPT or Gemini as the simulator (the default in many papers), which costs money and whose terms restrict using outputs to build models.
- **Consequences:** legally clean and free. Absolute scores aren't comparable with leaderboard entries that used other simulators.

## D-003: Three training stages
- **Decision:** SFT warm-up, then rejection-sampling fine-tuning on verified successes, then multi-turn GRPO.
- **Alternatives:** RL from the base model (unstable and slow to start); SFT only (no learning from experience).
- **Consequences:** each stage is measured separately, so the README shows what each one adds.

## D-004: Kaggle's two T4 GPUs: agent on one, simulator on the other
- **Decision:** GPU 0 runs the agent (serving or training) and GPU 1 runs the simulator, with fp16 and QLoRA (T4s have no bf16).
- **Alternatives:** Northeastern's Explorer GPUs (the owner chose not to use them); Colab (one GPU, kept as the fallback).
- **Consequences:** about 30 free GPU hours a week, so runs are budgeted per milestone.

## D-005: RL on a smaller model
- **Decision:** multi-turn RL runs on a 1.5-4B model. The 7-8B model gets SFT and rejection-sampling fine-tuning. 7-8B RL is a stretch goal.
- **Consequences:** RL fits free GPUs alongside the simulator. The README reports both models honestly.

## D-006: Synthetic tasks from deterministic templates
- **Decision:** taskforge builds tasks from the domain databases and policies, with gold actions validated by τ²-bench's evaluator, and with leakage exclusion against the test split.
- **Alternatives:** LLM-written tasks (harder to verify, and a leakage risk).
- **Consequences:** thousands of verifiable tasks with no licensing questions.

## D-007: The demo runs the small RL model on CPU
- **Decision:** a free Hugging Face CPU Space runs the small model as a Q4 GGUF with llama.cpp. The 7-8B results are shown through evaluation and recorded runs.
- **Consequences:** an always-on, free demo with honest latency.

## D-008: Weights & Biases for run tracking
- **Decision:** the free tier logs configs, commits, reward curves and dev metrics. Small result files are also committed to the repo.

## D-009: One commit per task, one pull request per milestone
- **Decision:** the same git practice as JoinPilot and SentinelDesk.

## D-010: Free compute only (Kaggle T4s, with free Colab as fallback)
- **Context:** a plan to use Colab A100s through a Google AI Pro subscription was dropped, because the subscription couldn't be verified.
- **Decision:** all GPU work runs on Kaggle's free T4s, with free Colab as the fallback. The 7-8B model gets SFT and rejection-sampling fine-tuning. Multi-turn RL runs on the small model (D-005). No paid compute of any kind.
- **Consequences:** about 90 GPU hours over about 4 weeks, tracked in docs/gpu-ledger.md. If free A100 access appears later, 7-8B RL can be added as an extra milestone without changing anything else.

## D-011: Pin τ²-bench at commit 768f3d8 and fetch its data separately
- **Context:** τ²-bench's Python package doesn't include its `data/` folder (databases, policies, tasks), and reads `TAU2_DATA_DIR` at import time.
- **Decision:** pin the package by git commit in `pyproject.toml` (`[tool.uv.sources]`), download only the four domains we use (no voice or audio files, about 37 MB) at the same commit with `resolve.tau2_data`, and vendor only the mock domain as a test fixture.
- **Alternatives:** a git submodule (pulls about 900 MB of results and audio); copying the data into the repo (bloats git and risks drifting from the package).
- **Consequences:** one commit hash controls both code and data, and a test checks they match. Kaggle jobs run the same fetch step.

## D-012: Keep litellm at τ²-bench's pinned version despite Dependabot alerts
- **Context:** GitHub reports 19 advisories against litellm 1.82.6 (pulled in by τ²-bench, which caps it below 1.82.7). Every advisory is in the LiteLLM **proxy server** (auth bypass, SQL injection in proxy key checks, proxy MCP/SSO/prompt endpoints, proxy SSRF).
- **Decision:** keep the version τ²-bench pins. Resolve-7B only calls the litellm client (`completion`) against our own vLLM server, never runs the litellm proxy, and never exposes litellm in the demo (which uses llama.cpp behind FastAPI).
- **Alternatives:** overriding the pin to a patched release (risks changing τ²-bench's agent and user-simulator behaviour, the thing we measure with); vendoring a patched τ²-bench (drifts from the official benchmark).
- **Consequences:** the alerts stay open and visible on GitHub. Revisit whenever τ²-bench raises its cap, and never add the litellm proxy to this project.

## D-013: Reward design: τ²-bench's deterministic checks, no LLM judge, small training penalties
- **Context:** at the pinned commit, τ²-bench's default scoring has two LLM-judged parts: 112 of 114 retail tasks include `NL_ASSERTION` (natural-language assertions graded by an LLM) in their reward basis, and the "communicate" check defaults to a semantic LLM judge. Our rules forbid LLM-judge rewards and closed-model calls.
- **Decision:**
  - **Task reward (what evaluation reports):** τ²-bench's own `evaluate_simulation`, run over the task with `NL_ASSERTION` removed from its reward basis, using τ²-bench's original **substring** communicate scorer (case-insensitive, commas ignored). It is the product of the remaining checks. After the drop: retail = final database state (DB); airline = DB + required facts told to the user; telecom = environment assertions (+ required actions on 20 tasks). Premature endings (step limit, errors, crashes) score 0, as in τ²-bench; a scoring error also scores 0 with a note. Tasks that τ²-bench would score 1.0 by construction (no criteria, nothing verifiable, DB-only with no reference actions) are rejected. Each result records what was excluded.
  - **Training reward (RL only):** task reward minus small penalties from `configs/rewards/default.yaml`: 0.05 per **invalid** call (an unknown tool, or arguments that fail the tool's schema), capped at 0.2, and 0.1 for hitting the step or error limit. Ordinary tool errors such as "order not found" are legitimate lookups (the reference solutions make 13 of them on retail train) and are counted separately, never penalized. Wall-clock timeouts aren't penalized, since they reflect server speed. Evaluation never uses these penalties.
  - **Policy violations (metric, not reward):** in a failed conversation, an executed write the reference solution doesn't contain (list order and int-vs-float don't matter, τ²-bench's `compare_args` is respected, each reference write matches once), or no write at all when one was required and the conversation ended normally.
- **Checked on real data:** replaying the reference solutions of all 74 retail and 30 airline train tasks gives 74/74 and 25/30 successes (the 5 airline misses are exactly the tasks that require telling the user specific facts, which a tool-only replay doesn't do), with 0 invalid calls, 0 penalties and 0 violations.
- **Alternatives:** τ²-bench's full default scoring (needs an LLM judge, usually a closed API model); an open-model judge (still an LLM judge, noisy and gameable); DB-only scoring (ignores airline's required facts); larger shaping such as per-step rewards (invites reward hacking and drifts from the benchmark's definition of success).
- **Consequences:** every reward is deterministic, free and reproducible from a saved trajectory. Retail scores measure database correctness but not the NL-assertion parts of τ²-bench's default, so our retail numbers are **not** comparable to leaderboard numbers (already true because of the open simulator); the README says so. Some tasks need no write and no stated fact (7 of 20 airline test, 2 of 40 retail test), so an agent that does nothing passes them: M2 reports this "always refuse" floor next to every baseline, and RL is watched for over-refusal. The penalties keep any success above any failure (a success scores at least 1 − 0.2 = 0.8; a failure at most 0).

## D-014: Models: Qwen3-8B agent, Qwen3-1.7B for RL, Qwen3-4B-Instruct-2507 as the user simulator
- **Context:** we need a 7-8B agent with native tool calling (SFT, rejection sampling), a 1.5-4B model for multi-turn RL (D-005), and one fixed open user simulator, all Apache 2.0 or MIT, running on Kaggle's free 2x T4 (16 GB each, compute capability 7.5: no bf16, no FlashAttention 2).
- **Decision (licenses and revisions checked on each Hugging Face card, 2026-11-27):**

| Role | Model | Revision | License | How it runs on T4 |
|---|---|---|---|---|
| Base agent (7-8B) | `Qwen/Qwen3-8B` | `b968826d` | Apache 2.0 | Trained with QLoRA (4-bit); served as `Qwen/Qwen3-8B-AWQ` (`4da05a8e`) on GPU 0, since fp16 8B (16.4 GB) doesn't fit one T4 |
| Small RL model | `Qwen/Qwen3-1.7B` | `70d244cc` | Apache 2.0 | fp16 on one T4, leaving room for training plus generation |
| User simulator | `Qwen/Qwen3-4B-Instruct-2507` | `cdbee75f` | Apache 2.0 | fp16 on GPU 1 (about 8 GB weights, the rest for its cache), temperature 0, fixed for every evaluation |

  All three use Qwen3's chat template and native (Hermes-style) tool calls, parsed by vLLM's `hermes` parser. Qwen3's thinking mode is turned off for the agents (`enable_thinking: false` per request): τ²-bench conversations run 10-30 turns, and thinking would multiply tokens and time on T4s.
- **Alternatives:**
  - **Qwen3.5 (4B / 9B, Apache 2.0, strongest reported τ²-bench scores for its size):** rejected for now. It is a multimodal model whose layers are three-quarters Gated-DeltaNet linear attention, which depends on newer Triton kernels with known SM75 (T4) issues, and its 9B doesn't fit one T4 in fp16. Qwen3 is a plain transformer with mature vLLM, Unsloth, TRL and llama.cpp support on T4. Revisit if free A100s appear.
  - **Gemma 4 E4B, Granite 4, Phi-4-mini, Mistral-7B-v0.3:** permissive, but either newer hybrid or multimodal architectures (same T4 risk), weaker reported tool calling, or older.
  - **Llama family:** custom license, not Apache/MIT.
  - **Qwen3-4B-Instruct-2507 as the RL model:** stronger, but identical to the simulator. Using a different, smaller checkpoint keeps agent and customer distinct and keeps RL fast enough for the GPU budget.
- **Consequences:**
  - One tokenizer and tool-call format across all models, so SFT data, rejection-sampled conversations and the GGUF demo share one formatter.
  - The 8B agent is evaluated through AWQ while trained adapters come from 4-bit QLoRA: a small quantization mismatch, measured once in M4 (dev results with AWQ vs bitsandbytes serving) and reported.
  - The simulator is the same family as the agents (as in most τ²-bench reporting, where GPT models simulate users for GPT agents). It is fixed and never trained, and failure analysis tracks simulator errors.
  - **Fallback rule for the RL model:** if Qwen3-1.7B still scores under 5% pass^1 on the dev pool after SFT (M4.4), switch RL to `Qwen/Qwen3-4B` (`1cfa9a72`, a different checkpoint from the simulator) and record it here.

## D-015: One fixed evaluation protocol file, and a seeded dev pool carved from train
- **Context:** the evaluation rules require identical simulator model, revision, prompt, temperature, seeds and limits for every system, and forbid tuning on the official test split.
- **Decision:**
  - `configs/eval/protocol.yaml` holds the fixed conditions: simulator endpoint (Qwen3-4B-Instruct-2507 at `cdbee75f`, τ²-bench's own simulator prompt, temperature 0, top_p 1, 512 max tokens), τ²-bench's default limits (200 steps, 10 errors), seed 1000 (trial t uses 1000 + t), k = 4 trials, pass^1 and pass^4, and the reward config. `resolve.run.load_eval_config` fills these in and **rejects** any eval config that sets the simulator, rollout limits, seed or reward config. Smoke runs may reduce trials; results record the protocol file used.
  - **Dev pool:** 20 of 74 retail and 10 of 30 airline train tasks, picked with seed 2026, **stratified by whether a task needs the agent to act** (a write, or a fact it must tell the user), and committed in `configs/splits/dev_pool.yaml` (with the τ²-bench commit). Stratifying matters: an always-refuse agent passes 16 of 30 airline train tasks (and 7 of 74 retail), and the first, unstratified draw put 7 such tasks into the 10-task airline dev pool. After stratifying, the always-refuse floor on dev is 0.50 airline and 0.05 retail, and every dev result is reported next to it. All tuning and stage-to-stage comparisons use `dev`; training uses the remaining `fit` tasks (54 retail, 20 airline) plus synthetic tasks (M3). A test checks dev ∪ fit equals the official train split and never touches test.
- **Alternatives:** repeating simulator settings in each eval config (easy to drift); carving dev from test (forbidden); no dev pool (forces tuning on test or on training tasks).
- **Consequences:** comparisons are fair by construction, and the 30 dev tasks cost about a third of a full test evaluation. Fewer real train tasks remain for training, which the synthetic task pools (M3) make up for.

## D-016: One training format: OpenAI chat messages rendered by Qwen3's own template
- **Context:** SFT data (Glaive), rejection-sampled τ²-bench conversations and inference must all present tools and tool calls to the model identically, or training teaches a format the model never sees when served.
- **Decision:** every training example is a `ChatExample`: OpenAI-style tool schemas plus `system` / `user` / `assistant` (text or `tool_calls` with JSON-object arguments) / `tool` messages, which is exactly what vLLM receives. Text is produced only by Qwen3's own chat template (pinned in the tokenizer at revision `b968826d`), never by a hand-written formatter; tests render examples through that exact template (vendored as a fixture) and check the `<tools>`, `<tool_call>` and `<tool_response>` text. Glaive's system preamble is replaced by a plain "You are a helpful assistant." because the template adds the tool block itself.
- **Turn-by-turn targets (for M4.1):** in non-thinking mode the template starts every **new** assistant reply with an empty `<think>\n\n</think>\n\n` block but renders **earlier** assistant turns without it. So SFT builds each assistant target from the prompt `apply_chat_template(messages[:i], add_generation_prompt=True, enable_thinking=False)`, exactly as vLLM prompts at inference, and trains only on the assistant tokens.
- **Glaive conversion:** of 112,960 records, 112,652 convert; 142 have malformed calls and 166 have a tool response with no preceding call. Both are rejected and counted, never repaired.
- **Alternatives:** a hand-written Hermes formatter (drifts from the real template); training on Glaive's raw text format (`<functioncall>`, `FUNCTION RESPONSE:`), which Qwen3 never sees at inference.
- **Consequences:** one formatter for SFT, rejection sampling and the GGUF demo. Any template change shows up as a failing test.

## D-017: Glaive SFT filters: tool-offering, valid calls, deduplicated
- **Context:** Glaive function-calling v2 has 112,960 records, but about a third offer no tools and about half repeat an earlier opening request with the same tools.
- **Decision:** keep conversations that convert cleanly (D-016), offer at least one tool, whose every call names a declared tool with its required arguments (malformed schemas count as invalid), that end with an assistant turn, that are 400 to 12,000 characters long (about 3,000 tokens, fitting T4 QLoRA sequences), and whose opening request plus tool names hasn't been seen before. Thresholds live in `configs/data/glaive_sft.yaml`; the counts for every stage are in `docs/data-report-glaive.md`.
- **Result:** 21,638 conversations (5 MB compressed, gitignored in `data/processed/`), 92% with at least one tool call; the rest teach when not to call a tool.
- **Alternatives:** keeping tool-free records (general chat, not our target skill); keeping duplicates (overweights a few templates); repairing malformed calls (would teach guessed formats).
- **Consequences:** M4's SFT samples from a clean, varied pool and can report exactly what it trained on. Glaive teaches the tool-call format and when to call; τ²-bench-specific behaviour (policies, confirmations) comes from rejection sampling (M5) and RL (M6).

## D-018: Synthetic tasks: policy-written templates, validated by replaying the gold actions
- **Context:** τ²-bench's train splits are small (54 retail and 20 airline tasks left after the dev pool), too few for rejection sampling and RL.
- **Decision:** `resolve.taskforge` builds tasks from deterministic templates written from each domain's **policy document and train split** (never from test tasks; the instruction style, such as "You do not remember your email address", follows train tasks). A template samples real entities that meet the policy's preconditions and writes the gold actions the policy requires (authentication by email or name + zip, the order lookup, then at most one write; refusal templates have no write). The expected final state is not hand-written: it is whatever the gold actions produce in τ²-bench's own environment. Each candidate is kept only if its gold actions run without tool errors, the database changes exactly when the gold has a write, a conversation replaying the gold scores task reward 1 under `resolve.rewards`, and its gold actions differ from every earlier task's. Tasks are graded on final database state, like retail.
- **Retail templates (v0.1):** cancel a pending order, return delivered items (original payment or a gift card), exchange a delivered item for a variant differing in one option, change a pending order's address, change payment, change the default address, and refuse to cancel a processed order (weighted low, since an agent that does nothing passes it).
- **Airline templates (v0.1):** cancel a business reservation, cancel a booking made within 24 hours, cancel an insured reservation for health reasons, refuse a change-of-plan cancellation (economy, uninsured, booked earlier), add checked bags (fees computed from the membership and cabin allowance), upgrade every segment's cabin, and correct a passenger's date of birth. Only reservations with no flown segment are used (the policy's clock is 2024-05-15 15:00). All seven validated on the real database.
- **Alternatives:** LLM-written tasks (harder to verify, a leakage risk and, with closed models, forbidden); copying train tasks with new entities (too few templates).
- **Consequences:** every synthetic task is verifiable by construction (60/60 real retail candidates validated in a first run). Templates are simpler than τ²-bench's multi-request tasks, so synthetic tasks teach the basic flows; real train tasks stay in the mix for the harder ones.

## D-019: Leakage guard for synthetic tasks: no test users, orders or reservations, no copied wording
- **Context:** synthetic tasks feed rejection sampling and RL, so any overlap with τ²-bench's test split would leak into training and inflate final results.
- **Decision:** `resolve.taskforge.dedupe` builds a guard from the official test split, which is read for this purpose only. Using an index of the domain database, it collects every **user, order and reservation** a test task touches: ids in its gold actions or instructions, users named by email or by full name and zip, users looked up by name and zip, and the owner of every order or reservation found. Shared catalog values (items, products, flight numbers, cancel reasons) are not entities. The same extraction runs on each synthetic task (the template's declared ids are not trusted alone), and any overlap rejects it. Instructions whose word trigrams overlap any test instruction's above a Jaccard threshold of 0.5 (`configs/data/taskforge.yaml`) are also rejected.
- **Review finding, fixed:** the first version resolved name + zip only through a lookup action in the gold. Real retail test tasks name the customer only in their instructions, so 10 test users slipped through and 42 pool tasks touched them. The guard now covers instructions, emails and order owners, and a fixture test task with exactly that shape guards against regressions.
- **Result:** 97 retail and 42 airline test identifiers excluded (31 and 17 users); 229 retail and 71 airline candidates rejected while generating; an independent re-audit of both regenerated pools finds 0 tasks touching a test entity; the most test-like kept instruction has similarity 0.19.
- **Alternatives:** excluding only ids in gold actions (misses users named in text); excluding catalog items too (no leakage benefit, and it would remove most exchanges); embedding similarity (needs a model; trigram Jaccard is deterministic and enough for template text).
- **Consequences:** about 6% of retail users are off-limits to synthetic tasks. The guard's counts are saved with every pool, and the experiment auditor checks them before training.

## D-020: Synthetic pools are regenerated deterministically, not published
- **Context:** the plan said to publish task pools to a private Hugging Face dataset for Kaggle jobs. That needs a Hugging Face token in the owner's account, and uploads are kept behind the owner's approval.
- **Decision:** pools are a pure function of the generator version, seed, templates and τ²-bench commit. `python -m resolve.taskforge --domain <d> --n <n> --seed <s>` writes the pool plus a manifest (counts, leak stats, worst similarity to test, SHA-256), and GPU jobs regenerate the same pool in a few CPU minutes and can check the SHA-256 against the committed report. `resolve.run` evaluates any pool with `split: pool:<file>`.
- **v1 pools (seed 1, after the review fixes):** 2,000 retail and 1,000 airline tasks (1,814 and 1,000 distinct requested changes); 229 and 71 candidates rejected for touching test-split entities; 0 leaks on re-audit; highest similarity of a kept task to a test instruction 0.19 and 0.11. Details in `docs/data-report-taskforge.md`.
- **Alternatives:** publishing to the Hub (needs credentials, adds a moving part); committing pools to git (3-4 MB per pool, bloats history).
- **Consequences:** no data hosting, and reproducibility is checked by hash. Publishing remains an option at release time (M8) if the owner wants it.
## D-021: BFCL subset as a general tool-calling regression check
- **Context:** fine-tuning on τ²-bench-style data could erode general tool calling. The eval plan asks for a fixed BFCL subset before and after training.
- **Decision:** `resolve.bfcl` samples 200 "simple" and 200 "multiple" Python questions (seed 0) from the Berkeley Function Calling Leaderboard (Apache 2.0) at commit `6ea57973`, sends each once through the same OpenAI-compatible client as everything else (thinking off, temperature 0), and checks the single tool call BFCL-style: right function, required arguments present, no unknown arguments, values among the allowed ones (`""` = optional, ints accepted for floats, strings compared case- and punctuation-insensitively). Errors count as wrong.
- **Alternatives:** BFCL's official harness (heavier dependencies and model handlers; we only need a fixed before/after comparison); multi-turn and live categories (slower, and τ²-bench already measures multi-turn).
- **Consequences:** a 400-question check that takes minutes per model. It approximates BFCL's AST checker, so numbers are compared only across our own checkpoints, never against the public leaderboard.

## D-022: SFT warm-up design: turn-level pairs, completion-only loss, QLoRA on T4
- **Context:** the warm-up should teach Qwen3's tool-call format and when to call a tool, with the exact text the model will see when served (D-016), on free T4s (16 GB, fp16 only).
- **Decision:**
  - **Data:** Glaive conversations (D-017) become turn-level pairs with `resolve.formats.turn_pairs`: the prompt is vLLM's generation prompt for that turn (non-thinking, ending in an empty think block) and the completion is that assistant reply ending in `<|im_end|>`. One random assistant turn per conversation (10,000 conversations for 8B, 12,000 for 1.7B), so each pair has a different context instead of re-training on the same history. An opening assistant message (τ²-bench's fixed greeting) is context only.
  - **Loss:** completion tokens only (TRL `completion_only_loss`), so prompts are masked.
  - **Model:** Qwen3-8B in 4-bit NF4 with double quantization and fp16 compute (QLoRA); Qwen3-1.7B in fp16 without quantization. LoRA r 16, alpha 32, dropout 0.05 on all attention and MLP projections; effective batch 16, cosine schedule, 3% warmup, one epoch, learning rate 1e-4 (8B) or 2e-4 (1.7B), max 3,072 tokens per pair, gradient checkpointing, checkpoints every 100 steps with resume.
  - **Libraries:** a pinned `train` dependency group (torch 2.14.0, transformers 5.23.0, peft 0.21.3, trl 1.18.0, accelerate 1.15.0, datasets 5.2.0, bitsandbytes 0.50.2), installed only in Kaggle jobs.
- **Alternatives:** whole-conversation sequences with all assistant turns as targets (cheaper, but earlier turns would be trained without the think block the model emits at inference); full fine-tuning (does not fit a T4); higher LoRA ranks (more memory, little expected gain for a format warm-up).
- **Consequences:** settings and results are completed in M4.5 after the dev evaluation. The 8B adapter is trained on an NF4 base but served on the AWQ base (D-014); M4.3 reports dev results so the mismatch is visible.

## D-023: Rejection sampling: training tasks only, verified successes, agent's exact view
- **Context:** stage 2 trains the SFT model on its own successful τ²-bench conversations, so the model learns the domain policies from conversations that provably worked.
- **Decision:** the SFT 8B agent attempts the `fit` tasks (4 trials each) and 300 synthetic tasks per domain (2 trials each) at temperature 0.8 / top_p 0.95, against the protocol's simulator (temperature 0). `resolve.rft` re-scores every saved conversation and keeps it only if the verifiable task reward is 1, it ended normally (customer or agent stop), and it had no invalid tool call; at most 2 per task, so easy tasks don't dominate. Kept conversations become training examples with τ²-bench's own agent system prompt and tool schemas. Any conversation for a dev or test task raises an error rather than being skipped. Synthetic pools of 300 are rebuilt in the job; the generator is sequential, so a 300-task pool equals the first 300 tasks of the 2,000-task pool (checked byte for byte).
- **Alternatives:** keeping partial successes (would teach wrong actions); sampling only real train tasks (74 tasks, too few successes); a closed model as teacher (forbidden).
- **Consequences:** acceptance rates per source are reported (they show how hard each source is for the SFT model). The RFT fine-tune (M5.3) mixes these with Glaive data so general tool use doesn't regress (checked with BFCL).

## D-024: The RFT fine-tune: a fresh adapter on verified successes plus Glaive
- **Decision:** M5.3 trains a new QLoRA adapter on the base Qwen3-8B (same settings as D-022) on all verified τ²-bench successes from M5.2 (up to 6 assistant turns from each, since these conversations are long and every turn was part of a success) mixed with 6,000 Glaive conversations (one turn each) to protect general tool calling. Pairs may be up to 6,144 tokens because τ²-bench prompts carry the full policy and tool schemas. The adapter is evaluated on the dev pool and the BFCL subset exactly like SFT.
- **Alternatives:** continuing to train the SFT adapter (stacks the two stages, harder to attribute gains); RFT data only (risks forgetting general tool use).
- **Consequences:** base, SFT and RFT are three separate, comparable systems on the same protocol (M5.4).

## D-025: SFT trains on one T4 with fp32 LoRA weights; required job steps fail fast
- **Context:** the first two M4.3 runs failed on Kaggle. The second showed that TRL 1.18 refuses `nn.DataParallel` when a single process sees both T4s, and the pinned source showed that TRL casts LoRA weights of 4-bit models to bf16, which T4s don't support in hardware and which fp16 mixed precision can't step.
- **Decision:** the SFT entry point makes only GPU 0 visible and casts trainable (LoRA) weights back to fp32, the usual QLoRA setup on fp16-only GPUs. Kaggle job steps marked `!` in `entry.txt` (data preparation, training) stop the job when they fail, so failures stop costing GPU quota on steps that depend on them.
- **Alternatives:** two-GPU data parallel with `accelerate launch` (roughly halves training time, since Kaggle charges per session rather than per GPU, but adds a launcher and per-rank device maps: worth revisiting for M5.3 if quota gets tight); bf16 adapters (unsupported on T4).
- **Consequences:** the second T4 idles during SFT. The vLLM evaluations in the same job still use both GPUs.

## D-026: Request timeouts belong to the protocol; concurrency fits the KV cache
- **Context:** the first M2.4 dev run (commit `fb9df83`) ran 12 conversations at once against the 8B AWQ agent on one T4, whose vLLM KV cache holds about 44,000 tokens (2.7 full-length conversations). The cache sat at 90-100%, the agent server averaged about 20 output tokens/s in total, and the client's default 120-second timeout cut off 38 of 120 8B conversations and 13 of 120 1.7B ones as `infrastructure_error`. Under the rules they counted as failures, so the base model was penalised for hardware slowness, and a faster or terser trained model would have looked better for the wrong reason.
- **Decision:** the protocol now fixes `request_timeout_s: 600` and `num_retries: 1` for both the agent and the simulator (eval configs may not set them), so a timeout only signals a real hang. Eval runs use as many concurrent conversations as the agent's KV cache holds at about 10,000 tokens each: 4 for the 8B agent and 8 for the 1.7B. The first M2.4 run is kept as a record but superseded; M2.4 is re-run under this protocol.
- **Alternatives:** keeping the run and excluding timeouts (breaks the rule that failures count, and hides a real cost); a longer timeout alone (still thrashes the KV cache, so each reply stays slow); a smaller `max_model_len` (would end long conversations early, which changes the task).
- **Consequences:** runs take about as long as before but conversations aren't cut short. All later comparisons use this protocol. Concurrency doesn't change the scores, only the timing.
