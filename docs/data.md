# Data, splits and licenses

## τ²-bench (environments, tasks, rewards)
- **Source:** `sierra-research/tau2-bench` on GitHub, MIT license. Install it at a pinned commit (record it in `pyproject.toml` and docs/decisions.md).
- **What we use:** domain databases, tools and policies; the official task splits; the evaluator; and the Gymnasium interface.
- **Pinned commit:** `768f3d8fe8528b4f32a5096f9ed008ae50f48ead` (2026-11-21). Domain data and the English language pack (user-simulator prompt text) are fetched at the same commit into gitignored `data/tau2/` with `uv run python -m resolve.tau2_data`. The tiny mock domain is vendored in `tests/fixtures/tau2_data/` (MIT, unmodified, with its license file) so tests run offline.
- **Official splits** (confirmed against the pinned commit in M0.3):

| Domain | Train | Test | Base (all) | Our use |
|---|---|---|---|---|
| Retail | 74 | 40 | 114 | Train on train, test on test |
| Airline | 30 | 20 | 50 | Train on train, test on test |
| Telecom | (not used) | 40 | 114 | Out-of-domain test only |

- **Dev pool:** carved from the train splits plus synthetic tasks, fixed in M2.3 and used for all tuning.
- **Credit:** Barres et al., 2025 (τ²-bench) and Yao et al., 2024 (τ-bench). Use the citations from the τ²-bench README.

## Glaive function-calling v2 (SFT warm-up)
- **Source:** `glaiveai/glaive-function-calling-v2` on the Hugging Face Hub, Apache 2.0, pinned at revision `e7f4b645` (file SHA-256 `e9b5d671…`), downloaded to gitignored `data/raw/glaive/` by `uv run python -m resolve.glaive`.
- **Parsing:** 112,960 records; 112,818 parse into typed conversations (tools from the system prompt, user / assistant / tool turns, tool calls with JSON arguments). 142 (0.13%) have malformed function calls in the source and are dropped, never repaired by guessing.
- **Processing:** filter out malformed calls, very short or very long conversations and duplicates, then convert to the base model's tool-call chat template. The filter report is saved with counts.
- **Credit:** Glaive AI, in the README and model card.

## Synthetic tasks (taskforge)
- **Where they come from:** `python -m resolve.taskforge --domain <retail|airline> --n <n> --seed <s>`, on the Mac, from τ²-bench's domain databases (MIT) and templates written from the domain policies and train split. No LLM is used. Pools are reproducible from the generator version, seed and τ²-bench commit, so GPU jobs regenerate them (D-020); counts and hashes are in `docs/data-report-taskforge.md`.
- **License:** our own work, released under this repository's MIT license; the underlying databases are τ²-bench's (MIT, credited).
- Every task has a gold action sequence and an expected final state, validated by τ²-bench's evaluator (the gold sequence must earn reward 1).
- **Leakage protection (D-019):** every user, order and reservation in a test-split task is excluded, including users named only by email or name and zip and the owners of test orders; the same extraction runs on each synthetic task. A near-duplicate check runs against test-split instructions, and the generator version, seed and leak counts are saved with each pool.
- Released under this repository's license.

## Rejection-sampled trajectories
- Produced by our own open models acting in τ²-bench environments against the open user simulator. Only fully successful conversations are kept.
- Stored compressed in a private Hugging Face dataset repo, never in git.

## Models (chosen in M2.1, see D-014)
| Role | Model | Revision | License |
|---|---|---|---|
| Base agent | `Qwen/Qwen3-8B` (served as `Qwen/Qwen3-8B-AWQ`) | `b968826d` / `4da05a8e` | Apache 2.0 |
| Small RL model | `Qwen/Qwen3-1.7B` | `70d244cc` | Apache 2.0 |
| User simulator | `Qwen/Qwen3-4B-Instruct-2507` | `cdbee75f` | Apache 2.0 |

Credit: Qwen Team, Alibaba (Qwen3 technical report, 2025), in the README and model cards.

## Never allowed
- Real customer data, scraped data or government data.
- Outputs from Gemini, OpenAI or any closed model (their terms restrict using outputs to build models), as a teacher, judge, simulator or data generator.
- Any test-split task content in training, tuning or task generation.
