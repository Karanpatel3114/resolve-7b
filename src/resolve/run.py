"""Run an evaluation from one YAML config and write a results folder.

``python -m resolve.run --config configs/eval/<name>.yaml --out <dir>``

On Kaggle, add ``--servers configs/serve/<name>.yaml --vllm <path>`` to start the
agent and user-simulator vLLM servers first; endpoints then point at them.

For every task in the chosen split and every trial, it runs a conversation
between the agent endpoint and the user-simulator endpoint, scores it with
``resolve.rewards``, and writes:

- ``trajectories.jsonl.gz``: every conversation (re-scorable later)
- ``results.jsonl``: one score per conversation
- ``metrics.json`` / ``metrics.md``: per-domain pass^k and rates with 95% CIs
- ``config.yaml`` and ``run_info.json``: exactly what ran, at which commits

Fixed evaluation conditions (simulator endpoint, rollout limits, seeds,
reward config) come only from the shared protocol file
(``configs/eval/protocol.yaml``); an eval config may not set them, so every
system faces the same simulator. Splits: tau2's official ones, ``all``, or our
``dev`` / ``fit`` pools (``configs/splits/dev_pool.yaml``). The official test
split only runs with ``--allow-test`` (milestone checkpoints and the final run).
Crashed conversations are counted as failures.
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import yaml
from pydantic import Field
from tau2.data_model.tasks import Task
from tau2.registry import registry

from resolve import clients
from resolve.config import ConfigError, StrictModel, load_config, load_yaml
from resolve.evaluate import DomainMetrics, EpisodeSummary, aggregate, summarize_episode
from resolve.paths import REPO_ROOT
from resolve.rewards import RewardConfig, RewardResult, score
from resolve.rollout import (
    AgentFactory,
    RolloutSettings,
    Trajectory,
    UserFactory,
    run_episode,
    save_trajectories,
)
from resolve.splits import load_dev_pool
from resolve.tau2_data import TAU2_COMMIT
from resolve.vllm_servers import ServersConfig, launch, stop

logger = logging.getLogger(__name__)
TEST_SPLIT = "test"
DEFAULT_PROTOCOL = "configs/eval/protocol.yaml"
PROTOCOL_ONLY_KEYS = frozenset({"user", "rollout", "seed", "rewards"})


class Protocol(StrictModel):
    """Conditions identical for every system we compare (evaluation rules)."""

    simulator: clients.EndpointConfig
    request_timeout_s: float = Field(
        gt=0, description="Per-request timeout for agent and simulator; must never bind normally"
    )
    num_retries: int = Field(ge=0, description="Client retries per request (agent and simulator)")
    rollout: RolloutSettings
    seed: int = Field(description="Trial t uses seed + t")
    trials: int = Field(gt=0)
    ks: list[int]
    rewards: str


class EvalConfig(StrictModel):
    """One evaluation run. Every system is compared under the same user/rollout settings."""

    name: str
    domains: list[str] = Field(min_length=1)
    split: str = Field(
        description="tau2 split (train, test, base), 'all', 'dev', 'fit' or 'pool:<file>[,<file>]'"
    )
    task_ids: list[str] | None = Field(default=None, description="Restrict to these task ids")
    task_limit: int | None = Field(default=None, gt=0, description="First N tasks (smoke runs)")
    trials: int = Field(gt=0)
    seed: int = Field(description="Trial t uses seed + t")
    agent: clients.EndpointConfig
    user: clients.EndpointConfig
    rollout: RolloutSettings = RolloutSettings()
    rewards: str = "configs/rewards/default.yaml"
    concurrency: int = Field(default=8, gt=0)
    ks: list[int] = Field(default_factory=lambda: [1, 4])
    protocol: str | None = Field(
        default=None, description="Protocol file the fixed settings came from"
    )


class SplitNotAllowedError(RuntimeError):
    """The config asks for the test split without --allow-test."""


def load_eval_config(path: str | Path) -> EvalConfig:
    """Load an eval config and fill the fixed conditions from its protocol file."""
    resolved = Path(path) if Path(path).is_absolute() else REPO_ROOT / path
    raw = load_yaml(resolved)
    overridden = PROTOCOL_ONLY_KEYS & raw.keys()
    if overridden:
        raise ConfigError(f"{path} sets {sorted(overridden)}, which only the protocol may set")
    timing = {"timeout_s", "num_retries"} & set(raw.get("agent") or {})
    if timing:
        raise ConfigError(f"{path} sets agent {sorted(timing)}, which only the protocol may set")
    protocol_path = raw.pop("protocol", DEFAULT_PROTOCOL)
    protocol = load_config(protocol_path, Protocol)
    timing_values = {"timeout_s": protocol.request_timeout_s, "num_retries": protocol.num_retries}
    if isinstance(raw.get("agent"), dict):
        raw["agent"] = {**raw["agent"], **timing_values}
    merged = {
        "user": protocol.simulator.model_copy(update=timing_values),
        "rollout": protocol.rollout,
        "seed": protocol.seed,
        "rewards": protocol.rewards,
        "trials": raw.pop("trials", protocol.trials),
        "ks": raw.pop("ks", protocol.ks),
        "protocol": protocol_path,
        **raw,
    }
    try:
        return EvalConfig.model_validate(merged)
    except ValueError as exc:
        raise ConfigError(f"Invalid eval config {path}:\n{exc}") from exc


def select_tasks(domain: str, config: EvalConfig) -> list[Task]:
    """Tasks for ``domain`` in the configured split, filtered and limited."""
    if config.split.startswith("pool:"):
        from resolve.taskforge.pool import load_pool

        files = config.split.removeprefix("pool:").split(",")
        pool_tasks = [t for f in files for t in load_pool(REPO_ROOT / f.strip())]
        tasks = {t.id: t for t in pool_tasks if t.user_scenario.instructions.domain == domain}
    else:
        tasks = {t.id: t for t in registry.get_tasks_loader(domain)()}
    if config.split == "all" or config.split.startswith("pool:"):
        ids = list(tasks)
    elif config.split in ("dev", "fit"):
        pool = load_dev_pool()
        ids = list(getattr(pool, config.split)[domain])
    else:
        loader = registry.get_task_splits_loader(domain)
        if loader is None:
            raise ValueError(f"{domain} has no task splits; use split: all")
        ids = list(loader()[config.split])
    if config.task_ids is not None:
        wanted = set(config.task_ids)
        ids = [i for i in ids if i in wanted]
    if config.task_limit is not None:
        ids = ids[: config.task_limit]
    return [tasks[i] for i in ids]


def _failed_summary(domain: str, task_id: str, trial: int, reason: str) -> EpisodeSummary:
    return EpisodeSummary(
        domain=domain,
        task_id=task_id,
        trial=trial,
        success=False,
        termination_reason=reason,
        agent_turns=0,
        tool_calls=0,
        invalid_calls=0,
        forbidden_writes=0,
        wrongful_refusal=False,
        transferred=False,
    )


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def metrics_markdown(config: EvalConfig, metrics: dict[str, DomainMetrics], errors: int) -> str:
    lines = [
        f"# {config.name}",
        "",
        f"Agent `{config.agent.model}`, user simulator `{config.user.model}`,"
        f" split `{config.split}`, {config.trials} trials per task."
        f" Runner errors (counted as failures): {errors}.",
        "",
        "| Domain | Tasks | " + " | ".join(f"pass^{k}" for k in config.ks) + " | Violations |"
        " Invalid calls | Avg turns | Transfers |",
        "|---|---:|" + "---:|" * len(config.ks) + "---:|---:|---:|---:|",
    ]
    for d, m in metrics.items():
        cells = [
            f"{m.pass_hat[k].value:.3f} [{m.pass_hat[k].low:.3f}, {m.pass_hat[k].high:.3f}]"
            if k in m.pass_hat
            else "n/a"
            for k in config.ks
        ]
        v = m.policy_violation_rate
        inv = "n/a" if m.invalid_call_rate is None else f"{m.invalid_call_rate.value:.3f}"
        lines.append(
            f"| {d} | {m.n_tasks} | " + " | ".join(cells) + f" | {v.value:.3f} [{v.low:.3f}, "
            f"{v.high:.3f}] | {inv} | {m.avg_agent_turns.value:.1f} | {m.transfer_rate.value:.3f} |"
        )
    lines += ["", "Intervals are 95% bootstrap over tasks.", "", "Endings:"]
    lines += [
        f"- {d}: " + ", ".join(f"{k} {v}" for k, v in sorted(m.endings.items()))
        for d, m in metrics.items()
    ]
    return "\n".join(lines) + "\n"


def run(
    config: EvalConfig,
    out_dir: Path,
    *,
    allow_test: bool = False,
    agent_factory: Callable[[clients.EndpointConfig], AgentFactory] | None = None,
    user_factory: Callable[[clients.EndpointConfig], UserFactory] | None = None,
) -> dict[str, DomainMetrics]:
    """Run ``config`` and write its results folder. Factories are overridable for tests."""
    if config.split == TEST_SPLIT and not allow_test:
        raise SplitNotAllowedError("the test split runs only with --allow-test (checkpoints)")
    reward_config = load_config(config.rewards, RewardConfig)
    make_agent = (agent_factory or (lambda e: lambda env: clients.make_agent(e, env)))(config.agent)
    make_user = (user_factory or (lambda e: lambda env, t: clients.make_user(e, env, t)))(
        config.user
    )
    jobs = [
        (domain, task, trial)
        for domain in config.domains
        for task in select_tasks(domain, config)
        for trial in range(config.trials)
    ]
    logger.info("Running %d conversations (%s)", len(jobs), config.name)

    def one(job: tuple[str, Task, int]) -> tuple[Trajectory | None, RewardResult | None, Any]:
        domain, task, trial = job
        try:
            traj = run_episode(
                domain,
                task,
                make_agent,
                make_user,
                seed=config.seed + trial,
                trial=trial,
                agent_model=config.agent.model,
                user_model=config.user.model,
                settings=config.rollout,
                agent_settings=config.agent.public_settings(),
                user_settings=config.user.public_settings(),
            )
            result = score(traj, reward_config, task)
            return traj, result, summarize_episode(traj, result, task)
        except Exception as exc:  # crashes count as failures, never as skipped
            logger.exception("Conversation failed: %s %s trial %d", domain, task.id, trial)
            return None, None, (_failed_summary(domain, task.id, trial, "runner_error"), repr(exc))

    started = time.time()
    with ThreadPoolExecutor(max_workers=config.concurrency) as pool:
        outcomes = list(pool.map(one, jobs))

    out_dir.mkdir(parents=True, exist_ok=True)
    trajectories = [t for t, _, _ in outcomes if t is not None]
    save_trajectories(out_dir / "trajectories.jsonl.gz", trajectories)
    summaries: list[EpisodeSummary] = []
    errors: list[dict[str, str]] = []
    with (out_dir / "results.jsonl").open("w") as f:
        for (domain, task, trial), (_, result, extra) in zip(jobs, outcomes, strict=True):
            if result is None:
                summary, message = extra
                errors.append(
                    {"domain": domain, "task_id": task.id, "trial": str(trial), "error": message}
                )
            else:
                summary = extra
                f.write(result.model_dump_json() + "\n")
            summaries.append(summary)
    expected: dict[str, list[str]] = {}
    for domain, task, _ in jobs:
        expected.setdefault(domain, []).append(task.id)
    metrics = aggregate(summaries, ks=config.ks, expected_task_ids=expected)
    (out_dir / "metrics.json").write_text(
        json.dumps({d: m.model_dump() for d, m in metrics.items()}, indent=2)
    )
    (out_dir / "metrics.md").write_text(metrics_markdown(config, metrics, len(errors)))
    (out_dir / "errors.json").write_text(json.dumps(errors, indent=2))
    (out_dir / "config.yaml").write_text(yaml.safe_dump(config.model_dump(), sort_keys=False))
    (out_dir / "run_info.json").write_text(
        json.dumps(
            {
                "resolve_commit": _git_commit(),
                "tau2_commit": TAU2_COMMIT,
                "protocol": config.protocol,
                "conversations": len(jobs),
                "runner_errors": len(errors),
                "wall_clock_s": round(time.time() - started, 1),
            },
            indent=2,
        )
    )
    return metrics


def with_servers(config: EvalConfig, servers: ServersConfig) -> EvalConfig:
    """Point the agent and user endpoints at the locally launched vLLM servers."""
    return config.model_copy(
        update={
            "agent": config.agent.model_copy(
                update={
                    "base_url": servers.agent.base_url,
                    "model": servers.agent.served_model_name,
                }
            ),
            "user": config.user.model_copy(
                update={"base_url": servers.user.base_url, "model": servers.user.served_model_name}
            ),
        }
    )


def quiet_tau2() -> None:
    """tau2 logs every message at DEBUG via loguru; keep only its warnings and errors."""

    from loguru import logger as tau2_logger

    tau2_logger.remove()
    tau2_logger.add(
        sys.stderr, level="WARNING", filter=lambda r: "get_response_cost" not in r["function"]
    )


REFUSAL = "I'm sorry, but I can't help with that request."


def floor_factories() -> tuple[Callable[[clients.EndpointConfig], AgentFactory], Any]:
    """An agent that refuses everything and a user who leaves: the do-nothing floor."""

    def agent(_: clients.EndpointConfig) -> AgentFactory:
        return lambda env: clients.FakeAgent(
            [clients.ScriptedTurn(content=REFUSAL)], tools=env.get_tools()
        )

    def user(_: clients.EndpointConfig) -> UserFactory:
        return lambda env, task: clients.FakeUser(["I need help with my request.", "###STOP###"])

    return agent, user


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--servers", help="configs/serve/*.yaml: launch vLLM servers first")
    parser.add_argument("--vllm", help="Path to the vllm executable (with --servers)")
    parser.add_argument(
        "--floor", action="store_true", help="Score an always-refuse agent instead (no models)"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    quiet_tau2()
    config = load_eval_config(args.config)
    if args.floor:
        agent, user = floor_factories()
        floor = config.model_copy(
            update={"name": f"{config.name}-always-refuse-floor", "trials": 1, "ks": [1]}
        )
        run(floor, args.out, allow_test=args.allow_test, agent_factory=agent, user_factory=user)
        return
    if args.servers is None:
        run(config, args.out, allow_test=args.allow_test)
        return
    if args.vllm is None:
        parser.error("--servers needs --vllm")
    servers = load_config(args.servers, ServersConfig)
    procs = launch(servers, args.vllm, args.out / "vllm-logs")
    try:
        run(with_servers(config, servers), args.out, allow_test=args.allow_test)
    finally:
        stop(procs)


if __name__ == "__main__":
    main()
