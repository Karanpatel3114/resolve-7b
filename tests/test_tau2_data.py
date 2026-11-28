"""tau2-bench is installed at the pinned commit and its mock domain works offline."""

import tomllib
from pathlib import Path

from resolve import tau2_data

FIXTURE_DATA_DIR = Path(__file__).parent / "fixtures" / "tau2_data"


def test_data_commit_matches_pinned_package() -> None:
    pyproject = tomllib.loads((tau2_data.REPO_ROOT / "pyproject.toml").read_text())
    assert pyproject["tool"]["uv"]["sources"]["tau2"]["rev"] == tau2_data.TAU2_COMMIT


def test_fixture_has_every_mock_file() -> None:
    mock_dir = tau2_data.domain_dir(FIXTURE_DATA_DIR, "mock")
    for name in tau2_data.DOMAIN_FILES["mock"]:
        assert (mock_dir / name).is_file(), name


def test_fetch_skips_existing_files(tmp_path: Path) -> None:
    mock_dir = tau2_data.domain_dir(tmp_path, "mock")
    mock_dir.mkdir(parents=True)
    for name in tau2_data.DOMAIN_FILES["mock"]:
        (mock_dir / name).write_text("{}")
    tau2_data.fetch(tmp_path, domains=("mock",))  # no network needed when files exist
    assert (mock_dir / "db.json").read_text() == "{}"


def test_mock_tasks_and_split_load() -> None:
    from tau2.registry import registry

    tasks = registry.get_tasks_loader("mock")()
    assert len(tasks) == 10
    assert "create_task_1" in {t.id for t in tasks}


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
