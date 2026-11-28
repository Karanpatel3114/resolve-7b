"""The dev pool: a fixed, seeded slice of tau2's train split used for all tuning.

tau2's official test split is never used for tuning (``.claude/rules/evaluation.md``).
Instead, a fixed number of train tasks per domain is set aside once, with a
recorded seed, as the dev pool. The draw is stratified by whether a task needs
the agent to act (a write, or a fact it must tell the user): over half of
airline's train tasks are passed by an agent that does nothing, so an
unstratified draw can leave a dev pool that barely measures anything.
Training uses the remaining train tasks ("fit"); every comparison during
development uses "dev". The carved ids live
in ``configs/splits/dev_pool.yaml`` so they never change silently.

``uv run python -m resolve.splits --seed 2026 --size retail=20 --size airline=10``
"""

from __future__ import annotations

import argparse
import random
from collections import defaultdict
from pathlib import Path

import yaml
from pydantic import Field, model_validator
from tau2.registry import registry

from resolve.config import StrictModel, load_config
from resolve.paths import CONFIG_DIR
from resolve.tau2_data import TAU2_COMMIT

DEV_POOL_PATH = CONFIG_DIR / "splits" / "dev_pool.yaml"


class DevPool(StrictModel):
    seed: int
    tau2_commit: str
    dev: dict[str, list[str]] = Field(description="domain -> dev task ids")
    fit: dict[str, list[str]] = Field(description="domain -> train task ids left for training")

    @model_validator(mode="after")
    def _disjoint(self) -> DevPool:
        for domain, ids in self.dev.items():
            if set(ids) & set(self.fit.get(domain, [])):
                raise ValueError(f"{domain}: dev and fit overlap")
        return self


def official_split(domain: str, name: str) -> list[str]:
    loader = registry.get_task_splits_loader(domain)
    if loader is None:
        raise ValueError(f"{domain} has no official splits")
    return list(loader()[name])


def needs_action(domain: str, task_id: str) -> bool:
    """Whether a do-nothing agent would fail the task (it needs a write or a stated fact)."""
    from resolve.evaluate import write_tools  # local: evaluate imports tau2 environments

    task = next(t for t in registry.get_tasks_loader(domain)() if t.id == task_id)
    criteria = task.evaluation_criteria
    writes = write_tools(domain)
    has_write = any(a.name in writes for a in (criteria.actions or [])) if criteria else False
    return has_write or bool(criteria and criteria.communicate_info)


def _stratified_sample(
    ids: list[str], labels: dict[str, str], n: int, rng: random.Random
) -> set[str]:
    """Sample ``n`` ids keeping each label's share (largest-remainder allocation)."""
    groups: dict[str, list[str]] = defaultdict(list)
    for i in sorted(ids):
        groups[labels[i]].append(i)
    quotas = {g: n * len(members) / len(ids) for g, members in groups.items()}
    alloc = {g: int(q) for g, q in quotas.items()}
    by_remainder = sorted(quotas, key=lambda g: (quotas[g] - alloc[g], g), reverse=True)
    for g in by_remainder[: n - sum(alloc.values())]:
        alloc[g] += 1
    return {i for g in sorted(groups) for i in rng.sample(groups[g], alloc[g])}


def carve(
    train_ids: dict[str, list[str]],
    sizes: dict[str, int],
    seed: int,
    strata: dict[str, dict[str, str]] | None = None,
) -> DevPool:
    """Pick ``sizes[domain]`` dev tasks from each domain's train ids, reproducibly.

    ``strata`` (domain -> task id -> label) keeps each label's share in dev.
    """
    dev: dict[str, list[str]] = {}
    fit: dict[str, list[str]] = {}
    for domain, ids in sorted(train_ids.items()):
        n = sizes[domain]
        if not 0 < n < len(ids):
            raise ValueError(f"{domain}: dev size {n} must be between 1 and {len(ids) - 1}")
        labels = (strata or {}).get(domain) or dict.fromkeys(ids, "all")
        chosen = _stratified_sample(ids, labels, n, random.Random(f"{seed}-{domain}"))
        dev[domain] = [i for i in ids if i in chosen]
        fit[domain] = [i for i in ids if i not in chosen]
    return DevPool(seed=seed, tau2_commit=TAU2_COMMIT, dev=dev, fit=fit)


def load_dev_pool(path: Path = DEV_POOL_PATH) -> DevPool:
    pool = load_config(path, DevPool)
    if pool.tau2_commit != TAU2_COMMIT:
        raise ValueError(f"{path} was carved at tau2 {pool.tau2_commit}, not {TAU2_COMMIT}")
    return pool


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--size", action="append", required=True, help="domain=count")
    parser.add_argument("--out", type=Path, default=DEV_POOL_PATH)
    args = parser.parse_args()
    sizes = {d: int(n) for d, n in (s.split("=") for s in args.size)}
    train = {d: official_split(d, "train") for d in sizes}
    strata = {
        d: {i: "action" if needs_action(d, i) else "no-action" for i in ids}
        for d, ids in train.items()
    }
    pool = carve(train, sizes, args.seed, strata)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    header = "# Generated by `python -m resolve.splits`; do not edit by hand (see D-015).\n"
    args.out.write_text(header + yaml.safe_dump(pool.model_dump(), sort_keys=False))


if __name__ == "__main__":
    main()
