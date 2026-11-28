"""Rejection-sampling fine-tuning data: keep only verified successful conversations.

The agent (e.g. the SFT model) attempts training tasks (``fit`` and synthetic
pools, never dev or test) several times each with sampling temperature, via
``resolve.run``. ``collect`` then re-scores every saved conversation itself and
keeps one only if tau2's verifiable reward is 1, it ended normally (the
customer or agent stopped), and it made no invalid tool call. Kept
conversations become ``ChatExample``s from the agent's view: tau2's own agent
system prompt and tool schemas, exactly what the model saw.

``python -m resolve.rft --runs <run dir>... --pools <pool file>... --out <file.jsonl.gz>``
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path
from typing import Any

from tau2.agent.llm_agent import AGENT_INSTRUCTION, SYSTEM_PROMPT
from tau2.data_model.tasks import Task
from tau2.registry import registry

from resolve.evaluate import NORMAL_ENDINGS
from resolve.formats import ChatExample, from_trajectory
from resolve.rewards import RewardConfig, RewardResult, score
from resolve.rollout import Trajectory, load_trajectories
from resolve.splits import load_dev_pool
from resolve.taskforge.pool import load_pool

logger = logging.getLogger(__name__)
_NO_PENALTY = RewardConfig(invalid_call_penalty=0, invalid_call_penalty_cap=0, runaway_penalty=0)


@cache
def agent_view(domain: str) -> tuple[str, list[dict[str, Any]]]:
    """The system prompt and tool schemas tau2's LLMAgent sends for ``domain``."""
    env = registry.get_env_constructor(domain)()
    prompt = SYSTEM_PROMPT.format(
        domain_policy=env.get_policy(), agent_instruction=AGENT_INSTRUCTION
    )
    return prompt, [t.openai_schema for t in env.get_tools()]


def accepted(trajectory: Trajectory, result: RewardResult) -> bool:
    return (
        result.success
        and result.invalid_calls == 0
        and trajectory.termination_reason in NORMAL_ENDINGS
        and trajectory.error is None
    )


def forbidden_ids() -> set[tuple[str, str]]:
    """(domain, task id) pairs that must never become training data: dev and test tasks."""
    banned: set[tuple[str, str]] = set()
    for domain, ids in load_dev_pool().dev.items():
        banned |= {(domain, i) for i in ids}
    for domain in ("retail", "airline", "telecom"):
        loader = registry.get_task_splits_loader(domain)
        try:
            splits = loader() if loader is not None else None
        except FileNotFoundError:  # domain data not fetched (e.g. telecom in test fixtures)
            splits = None
        banned |= {(domain, i) for i in (splits or {}).get("test", [])}
    return banned


def collect(
    trajectory_files: list[Path], pool_files: list[Path], max_per_task: int
) -> tuple[list[ChatExample], dict[str, Any]]:
    """Re-score saved conversations and keep verified successes (at most ``max_per_task`` each)."""
    synthetic: dict[str, Task] = {t.id: t for p in pool_files for t in load_pool(p)}
    official: dict[str, dict[str, Task]] = {}
    banned = forbidden_ids()
    kept: list[ChatExample] = []
    per_task: Counter[tuple[str, str]] = Counter()
    stats: dict[str, Counter[str]] = defaultdict(Counter)
    for path in trajectory_files:
        for traj in load_trajectories(path):
            key = (traj.domain, traj.task_id)
            group = stats["synthetic" if traj.task_id in synthetic else f"{traj.domain}-train"]
            group["attempts"] += 1
            if key in banned:
                raise ValueError(f"{key} is a dev or test task; it must never be training data")
            if traj.task_id in synthetic:
                task = synthetic[traj.task_id]
            else:
                if traj.domain not in official:
                    official[traj.domain] = {
                        t.id: t for t in registry.get_tasks_loader(traj.domain)()
                    }
                task = official[traj.domain][traj.task_id]
            if not accepted(traj, score(traj, _NO_PENALTY, task)):
                continue
            group["successes"] += 1
            if per_task[key] >= max_per_task:
                continue
            per_task[key] += 1
            prompt, tools = agent_view(traj.domain)
            kept.append(from_trajectory(traj, prompt, tools))
            group["kept"] += 1
    summary: dict[str, Any] = {
        name: {**dict(c), "acceptance": round(c["successes"] / max(c["attempts"], 1), 3)}
        for name, c in sorted(stats.items())
    }
    summary["tasks_with_a_success"] = len(per_task)
    summary["examples"] = len(kept)
    return kept, summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--runs", nargs="+", type=Path, required=True, help="resolve.run output dirs"
    )
    parser.add_argument("--pools", nargs="*", type=Path, default=[])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-per-task", type=int, default=2)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    files = [d / "trajectories.jsonl.gz" for d in args.runs]
    examples, summary = collect(files, args.pools, args.max_per_task)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out, "wt", encoding="utf-8") as f:
        for ex in examples:
            f.write(ex.model_dump_json() + "\n")
    Path(f"{args.out}.summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    logger.info("Kept %d verified conversations: %s", len(examples), summary)


if __name__ == "__main__":
    main()
