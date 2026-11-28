"""Load YAML configs into Pydantic models, and secrets from the environment.

Every run names a YAML file in ``configs/``. Hyperparameters, thresholds and
model IDs live there, never inline in code. Secrets never live in YAML: they
come from environment variables (a local ``.env`` file, or Kaggle Secrets).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, SecretStr

from resolve.paths import REPO_ROOT

DEFAULT_WANDB_PROJECT = "resolve-7b"


class StrictModel(BaseModel):
    """Base for every config: unknown keys are errors, so typos never pass silently."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class ConfigError(ValueError):
    """Raised when a config file is missing, not a mapping, or fails validation."""


def load_yaml(path: Path) -> dict[str, Any]:
    """Read a YAML file whose top level must be a mapping."""
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"Malformed YAML in {path}:\n{exc}") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"Config file must contain a mapping at the top level: {path}")
    return data


def load_config[ModelT: BaseModel](path: Path | str, model: type[ModelT]) -> ModelT:
    """Load ``path`` and validate it as ``model``.

    Relative paths resolve against the repo root, e.g. ``configs/eval/dev.yaml``,
    so a config means the same file no matter where a command runs from.
    """
    resolved = Path(path)
    if not resolved.is_absolute():
        resolved = REPO_ROOT / resolved
    try:
        return model.model_validate(load_yaml(resolved))
    except ConfigError:
        raise
    except ValueError as exc:  # pydantic.ValidationError is a ValueError
        raise ConfigError(f"Invalid config {resolved}:\n{exc}") from exc


class Secrets(BaseModel):
    """Secrets read from the environment. Values are masked when printed or logged."""

    model_config = ConfigDict(frozen=True)

    hf_token: SecretStr | None = None
    hf_username: str | None = None
    wandb_api_key: SecretStr | None = None
    wandb_project: str = DEFAULT_WANDB_PROJECT
    kaggle_username: str | None = None


def load_secrets(env_file: Path | None = REPO_ROOT / ".env") -> Secrets:
    """Load secrets from ``env_file`` (if present) and the process environment.

    Existing environment variables win over the file, so Kaggle Secrets and CI
    variables are never overwritten by a stale local file.
    """
    if env_file is not None and env_file.is_file():
        load_dotenv(env_file, override=False)

    def get(name: str) -> str | None:
        value = os.environ.get(name)
        return value or None

    return Secrets(
        hf_token=SecretStr(v) if (v := get("HF_TOKEN")) else None,
        hf_username=get("HF_USERNAME"),
        wandb_api_key=SecretStr(v) if (v := get("WANDB_API_KEY")) else None,
        wandb_project=get("WANDB_PROJECT") or DEFAULT_WANDB_PROJECT,
        kaggle_username=get("KAGGLE_USERNAME"),
    )
