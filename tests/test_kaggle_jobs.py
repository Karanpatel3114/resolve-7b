"""Every Kaggle job folder is private, on T4 x2, references real configs, and holds no secrets."""

from __future__ import annotations

import json
import re

import pytest

from resolve.config import load_config
from resolve.paths import REPO_ROOT
from resolve.run import EvalConfig
from resolve.vllm_servers import ServersConfig

KAGGLE = REPO_ROOT / "kaggle"
JOBS = sorted(p.parent for p in KAGGLE.glob("*/kernel-metadata.json"))


def test_there_is_at_least_one_job() -> None:
    assert JOBS


@pytest.mark.parametrize("job", JOBS, ids=lambda p: p.name)
def test_metadata_is_private_gpu_and_internet(job) -> None:  # type: ignore[no-untyped-def]
    meta = json.loads((job / "kernel-metadata.json").read_text())
    assert meta["id"] == f"karanpatel3114/resolve-7b-{job.name}"
    assert meta["is_private"] == "true"
    assert meta["enable_gpu"] == "true" and meta["enable_internet"] == "true"
    assert meta["machine_shape"] == "NvidiaTeslaT4"  # GPU T4 x2
    assert meta["code_file"] == "job.py"


@pytest.mark.parametrize("job", JOBS, ids=lambda p: p.name)
def test_entry_references_existing_configs_and_renders(job) -> None:  # type: ignore[no-untyped-def]
    entry = (job / "entry.txt").read_text().strip()
    for path in re.findall(r"configs/\S+\.yaml", entry):
        assert (REPO_ROOT / path).is_file(), path
    rendered = (
        (KAGGLE / "job_template.py")
        .read_text()
        .replace("__RESOLVE_COMMIT__", "0" * 40)
        .replace("__ENTRY__", entry)
    )
    assert "__" + "RESOLVE_COMMIT__" not in rendered
    compile(rendered, f"{job.name}/job.py", "exec")


def test_job_files_contain_no_secrets() -> None:
    pattern = re.compile(r"KGAT_[0-9a-f]{8,}|hf_[A-Za-z0-9]{30,}|WANDB_API_KEY\s*=")
    for path in KAGGLE.rglob("*"):
        if path.is_file():
            assert not pattern.search(path.read_text()), path


def test_repo_serve_and_eval_configs_load() -> None:
    servers = load_config("configs/serve/qwen3_t4x2.yaml", ServersConfig)
    assert servers.agent.gpu != servers.user.gpu
    smoke = load_config("configs/eval/m2_smoke.yaml", EvalConfig)
    assert smoke.split != "test"
