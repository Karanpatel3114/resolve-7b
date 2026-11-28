"""Every Kaggle job folder is private, on T4 x2, references real configs, and holds no secrets."""

from __future__ import annotations

import importlib.util
import json
import re

import pytest

from resolve.config import load_config
from resolve.paths import REPO_ROOT
from resolve.run import load_eval_config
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


def _render_module():  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location("render", KAGGLE / "render.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("job", JOBS, ids=lambda p: p.name)
def test_entry_references_existing_configs_and_renders(job) -> None:  # type: ignore[no-untyped-def]
    entry = (job / "entry.txt").read_text()
    for path in re.findall(r"configs/\S+\.yaml", entry):
        assert (REPO_ROOT / path).is_file(), path
    rendered = _render_module().render(job.name, "0" * 40)
    assert "__" + "RESOLVE_COMMIT__" not in rendered and "__" + "ENTRIES__" not in rendered
    compile(rendered, f"{job.name}/job.py", "exec")
    namespace: dict[str, object] = {}
    exec(rendered.split("def sh(")[0], namespace)  # constants only; runs nothing
    entries = namespace["ENTRIES"]
    assert isinstance(entries, list) and entries
    commands = [e.removeprefix("!").removeprefix("--group train ") for e in entries]
    assert all(c.startswith("python -m resolve.") for c in commands)


def test_job_files_contain_no_secrets() -> None:
    pattern = re.compile(r"KGAT_[0-9a-f]{8,}|hf_[A-Za-z0-9]{30,}|WANDB_API_KEY\s*=")
    for path in KAGGLE.rglob("*"):
        if path.is_file() and "__pycache__" not in path.parts:
            assert not pattern.search(path.read_text()), path


def test_repo_serve_and_eval_configs_load() -> None:
    servers = load_config("configs/serve/qwen3_t4x2.yaml", ServersConfig)
    assert servers.agent.gpu != servers.user.gpu
    smoke = load_eval_config("configs/eval/m2_smoke.yaml")
    assert smoke.split != "test"


def test_every_serve_config_uses_the_same_simulator() -> None:
    sims = {
        p.name: load_config(p, ServersConfig).user
        for p in sorted((REPO_ROOT / "configs" / "serve").glob("*.yaml"))
    }
    assert len(sims) >= 2
    assert len({s.model_dump_json() for s in sims.values()}) == 1, sims
