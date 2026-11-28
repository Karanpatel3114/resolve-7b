# Resolve-7B

[![checks](https://github.com/Karanpatel3114/resolve-7b/actions/workflows/checks.yml/badge.svg)](https://github.com/Karanpatel3114/resolve-7b/actions/workflows/checks.yml)

**An open customer-service agent that does the work, not just the talking.**

Resolve-7B reads a company's policy, talks with a customer, looks things up and takes real actions through tools: cancelling an order, processing an exchange, changing a flight. It refuses or hands off to a human when the policy says no. It is trained the way a new employee learns, by practising thousands of simulated conversations and being rewarded only when the final state of the company's database is exactly right.

> Status: in development. Results, the live demo and model links will appear here as milestones land. See [docs/PLAN.md](docs/PLAN.md).

## How it works

1. **SFT warm-up:** QLoRA fine-tuning of an open 7-8B model on multi-turn tool-calling conversations (Glaive function-calling v2).
2. **Rejection-sampling fine-tuning:** the model practises on τ²-bench train tasks and our synthetic tasks against an open simulated customer; only conversations τ²-bench scores as fully successful are kept.
3. **Multi-turn RL (GRPO):** a smaller model is trained with τ²-bench's verifiable rewards (final database state and required actions).

Every system is evaluated on τ²-bench's official held-out test tasks (retail, airline, and telecom as an unseen domain) with the same open user simulator, reporting pass^1 and pass^k with confidence intervals.

## Principles

- **Verifiable rewards only:** τ²-bench's evaluator decides success. No LLM judges.
- **Leakage-proof:** test tasks never touch training, tuning or synthetic data.
- **Clean licenses:** MIT and Apache 2.0 inputs only, and no outputs from closed models anywhere.
- **Free compute:** all GPU work runs on free Kaggle T4s (Colab as fallback).

## Results

_Coming after the final evaluation (milestone M7)._

## Quick start (development)

```bash
uv sync                                   # Python 3.12 environment
uv run python -m resolve.tau2_data        # fetch tau2-bench domain data (about 37 MB)
uv run ruff check . && uv run ruff format --check . && uv run mypy src/resolve && uv run pytest -q
```

## Repository layout

| Path | Contents |
|---|---|
| `src/resolve/` | Python package: data, taskforge, clients, rollout, rewards, train, rl, evaluate, serve |
| `tests/` | Offline pytest suite (mock domain, fake clients) |
| `configs/` | YAML configs for every run |
| `kaggle/`, `colab/` | GPU job notebooks |
| `docs/` | Spec, plan, data, evaluation plan, decision log |

## Credits

- **τ²-bench** (MIT): environments, tasks and evaluator. Barres et al., 2025, [arXiv:2506.07982](https://arxiv.org/abs/2506.07982); building on **τ-bench**, Yao et al., 2024, [arXiv:2406.12045](https://arxiv.org/abs/2406.12045).
- **Glaive function-calling v2** (Apache 2.0) by Glaive AI: SFT warm-up data.
- Base and simulator models are credited in [docs/data.md](docs/data.md) and the model cards once chosen.
- Built with [Claude Code](https://claude.com/claude-code) as an AI pair programmer.

```bibtex
@misc{barres2025tau2,
  title={$\tau^2$-Bench: Evaluating Conversational Agents in a Dual-Control Environment},
  author={Victor Barres and Honghua Dong and Soham Ray and Xujie Si and Karthik Narasimhan},
  year={2025}, eprint={2506.07982}, archivePrefix={arXiv}, primaryClass={cs.AI}
}
@misc{yao2024tau,
  title={$\tau$-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains},
  author={Shunyu Yao and Noah Shinn and Pedram Razavi and Karthik Narasimhan},
  year={2024}, eprint={2406.12045}, archivePrefix={arXiv}
}
```

## License

MIT. See [LICENSE](LICENSE).
