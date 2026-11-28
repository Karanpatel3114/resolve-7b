"""Compare evaluation runs on the same tasks, with paired confidence intervals.

``python -m resolve.compare --runs base=<dir> sft=<dir> rft=<dir> [--floor <dir>] --out <file.md>``

Each run's saved conversations are re-scored with the current scorer (so runs
made by older code are judged identically). Per domain it reports pass^1 with
a 95% bootstrap interval, and for every system after the first, the
difference from the first system with a **paired** bootstrap over tasks: the
same tasks are resampled for both runs, which is the fair test for small test
sets. A difference whose interval includes 0 is labelled "within noise".
"""

from __future__ import annotations

import argparse
import logging
from collections import defaultdict
from pathlib import Path

import numpy as np
from tau2.data_model.tasks import Task
from tau2.registry import registry

from resolve.evaluate import Estimate, bootstrap
from resolve.rewards import RewardConfig, score
from resolve.rollout import load_trajectories

logger = logging.getLogger(__name__)
_NO_PENALTY = RewardConfig(invalid_call_penalty=0, invalid_call_penalty_cap=0, runaway_penalty=0)

# run -> domain -> task id -> success rate over trials
TaskRates = dict[str, dict[str, float]]


def task_success_rates(run_dir: Path) -> TaskRates:
    """Re-score a run's conversations; return each task's success rate per domain."""
    tasks: dict[str, dict[str, Task]] = {}
    outcomes: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    for traj in load_trajectories(run_dir / "trajectories.jsonl.gz"):
        if traj.domain not in tasks:
            tasks[traj.domain] = {t.id: t for t in registry.get_tasks_loader(traj.domain)()}
        result = score(traj, _NO_PENALTY, tasks[traj.domain][traj.task_id])
        outcomes[traj.domain][traj.task_id].append(result.success)
    return {
        d: {t: float(np.mean(v)) for t, v in by_task.items()} for d, by_task in outcomes.items()
    }


def paired_difference(
    a: dict[str, float], b: dict[str, float], n_resamples: int = 10_000, seed: int = 0
) -> Estimate:
    """pass^1(b) - pass^1(a) over the tasks both runs have, with a paired bootstrap."""
    shared = sorted(set(a) & set(b))
    if not shared:
        raise ValueError("the runs share no tasks")
    diffs = np.array([b[t] - a[t] for t in shared])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_resamples, len(diffs)))
    low, high = np.percentile(diffs[idx].mean(axis=1), [2.5, 97.5])
    return Estimate(value=float(diffs.mean()), low=float(low), high=float(high))


def verdict(diff: Estimate) -> str:
    if diff.low <= 0 <= diff.high:
        return "within noise"
    return "better" if diff.value > 0 else "worse"


def compare_markdown(runs: dict[str, TaskRates], floor: TaskRates | None = None) -> str:
    names = list(runs)
    domains = sorted({d for rates in runs.values() for d in rates})
    lines = [
        "| Domain | System | Tasks | pass^1 [95% CI] | vs " + names[0] + " [paired 95% CI] |",
        "|---|---|---:|---|---|",
    ]
    for domain in domains:
        reference = runs[names[0]].get(domain, {})
        for name in names:
            rates = runs[name].get(domain)
            if not rates:
                continue
            est = bootstrap(list(rates.values()))
            cell = f"{est.value:.3f} [{est.low:.3f}, {est.high:.3f}]"
            if name == names[0]:
                delta = "-"
            else:
                d = paired_difference(reference, rates)
                delta = f"{d.value:+.3f} [{d.low:+.3f}, {d.high:+.3f}] ({verdict(d)})"
            lines.append(f"| {domain} | {name} | {len(rates)} | {cell} | {delta} |")
        if floor and domain in floor:
            f = bootstrap(list(floor[domain].values()))
            lines.append(
                f"| {domain} | always-refuse floor | {len(floor[domain])} | {f.value:.3f} | - |"
            )
    lines += [
        "",
        "pass^1 averages each task's success rate over its trials. Differences use a paired",
        "bootstrap over the tasks both runs share; intervals including 0 are within noise.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", required=True, help="name=run_dir, reference first")
    parser.add_argument("--floor", type=Path, help="always-refuse floor run dir")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    runs = {
        name: task_success_rates(Path(path)) for name, path in (r.split("=", 1) for r in args.runs)
    }
    floor = task_success_rates(args.floor) if args.floor else None
    args.out.write_text(compare_markdown(runs, floor))
    logger.info("Wrote %s", args.out)


if __name__ == "__main__":
    main()
