"""YAML configs load into strict Pydantic models; secrets stay masked."""

from pathlib import Path

import pytest

from resolve.config import (
    ConfigError,
    StrictModel,
    load_config,
    load_secrets,
)
from resolve.paths import REPO_ROOT


class ExampleConfig(StrictModel):
    model_id: str
    temperature: float = 0.0
    seeds: list[int]


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "cfg.yaml"
    path.write_text(text)
    return path


def test_loads_valid_yaml(tmp_path: Path) -> None:
    cfg = load_config(write(tmp_path, "model_id: m\nseeds: [1, 2]\n"), ExampleConfig)
    assert cfg == ExampleConfig(model_id="m", seeds=[1, 2])


def test_unknown_key_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="temprature"):
        load_config(write(tmp_path, "model_id: m\nseeds: [1]\ntemprature: 0.7\n"), ExampleConfig)


def test_wrong_type_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        load_config(write(tmp_path, "model_id: m\nseeds: one\n"), ExampleConfig)


def test_missing_file_and_non_mapping(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.yaml", ExampleConfig)
    with pytest.raises(ConfigError, match="mapping"):
        load_config(write(tmp_path, "- a\n- b\n"), ExampleConfig)


def test_malformed_yaml_is_a_config_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="Malformed"):
        load_config(write(tmp_path, "model_id: [unclosed\n"), ExampleConfig)


def test_relative_paths_resolve_against_repo_root(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=str(REPO_ROOT / "configs" / "missing.yaml")):
        load_config("configs/missing.yaml", ExampleConfig)


def test_secrets_are_masked_and_env_wins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("HF_TOKEN=from_file\nWANDB_API_KEY=wandb_file\n")
    for name in ("HF_TOKEN", "WANDB_API_KEY", "HF_USERNAME", "KAGGLE_USERNAME", "WANDB_PROJECT"):
        monkeypatch.setenv(name, "")  # so monkeypatch undoes values set from the file
        monkeypatch.delenv(name)
    monkeypatch.setenv("HF_TOKEN", "from_env")

    secrets = load_secrets(env_file)

    assert secrets.hf_token is not None
    assert secrets.hf_token.get_secret_value() == "from_env"
    assert "from_env" not in repr(secrets)
    assert secrets.wandb_api_key is not None
    assert secrets.wandb_api_key.get_secret_value() == "wandb_file"
    assert "wandb_file" not in str(secrets)


def test_env_example_lists_every_secret_with_dummy_values() -> None:
    text = (REPO_ROOT / ".env.example").read_text()
    for name in ("HF_TOKEN", "HF_USERNAME", "WANDB_API_KEY", "WANDB_PROJECT", "KAGGLE_USERNAME"):
        assert f"{name}=" in text
    assert "KGAT_" not in text
    assert "hf_dummy" in text
