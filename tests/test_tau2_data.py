"""tau2-bench is installed at the pinned commit and its mock domain works offline."""

import json
import tomllib
import urllib.request
from importlib.metadata import distribution
from pathlib import Path

import pytest

from resolve import tau2_data
from resolve.paths import REPO_ROOT

FIXTURE_DATA_DIR = Path(__file__).parent / "fixtures" / "tau2_data"


def test_data_commit_matches_pinned_package() -> None:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
    assert pyproject["tool"]["uv"]["sources"]["tau2"]["rev"] == tau2_data.TAU2_COMMIT


def test_installed_tau2_is_the_pinned_commit() -> None:
    direct_url = json.loads(distribution("tau2").read_text("direct_url.json") or "{}")
    assert direct_url["vcs_info"]["commit_id"] == tau2_data.TAU2_COMMIT


def test_fixture_has_every_mock_file() -> None:
    mock_dir = tau2_data.domain_dir(FIXTURE_DATA_DIR, "mock")
    for name in tau2_data.DATA_FILES["domains/mock"]:
        assert (mock_dir / name).is_file(), name


def _no_network(*args: object, **kwargs: object) -> None:
    raise AssertionError("fetch tried to download a file that already exists")


def test_fetch_skips_existing_files_and_writes_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(urllib.request, "urlopen", _no_network)
    mock_dir = tau2_data.domain_dir(tmp_path, "mock")
    mock_dir.mkdir(parents=True)
    for name in tau2_data.DATA_FILES["domains/mock"]:
        (mock_dir / name).write_text("{}")
    tau2_data.fetch(tmp_path, groups=("domains/mock",))
    assert (mock_dir / "db.json").read_text() == "{}"
    assert (tmp_path / "COMMIT").read_text().strip() == tau2_data.TAU2_COMMIT


def test_fetch_refuses_data_from_another_commit(tmp_path: Path) -> None:
    (tmp_path / "COMMIT").write_text("0" * 40)
    with pytest.raises(tau2_data.StaleDataError):
        tau2_data.fetch(tmp_path, groups=("domains/mock",))


def test_mock_tasks_load_and_split_file_ids_exist() -> None:
    from tau2.registry import registry

    tasks = registry.get_tasks_loader("mock")()
    task_ids = {t.id for t in tasks}
    assert len(tasks) == 10
    assert "create_task_1" in task_ids
    # tau2 registers no split loader for mock, so check the fixture's split file directly.
    split_file = tau2_data.domain_dir(FIXTURE_DATA_DIR, "mock") / "split_tasks.json"
    assert set(json.loads(split_file.read_text())["base"]) <= task_ids


def test_gold_action_changes_mock_database_deterministically() -> None:
    from tau2.registry import registry

    task = next(t for t in registry.get_tasks_loader("mock")() if t.id == "create_task_1")
    assert task.evaluation_criteria is not None
    actions = task.evaluation_criteria.actions or []
    make_env = registry.get_env_constructor("mock")

    hashes = []
    for _ in range(2):
        env = make_env()
        before = env.get_db_hash()
        for action in actions:
            env.use_tool(action.name, **action.arguments)
        assert env.get_db_hash() != before
        hashes.append(env.get_db_hash())
    assert hashes[0] == hashes[1]
