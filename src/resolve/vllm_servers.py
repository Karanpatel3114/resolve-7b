"""Start the agent and user-simulator vLLM servers on Kaggle's two T4s.

vLLM runs from its own virtual environment as separate processes (one per
GPU), so this package never imports torch or vLLM. ``launch`` builds each
``vllm serve`` command from a YAML config, starts it with
``CUDA_VISIBLE_DEVICES`` set, and waits for ``/health``.

Used by ``python -m resolve.run --servers ... --vllm ...`` in GPU jobs only, never on the Mac.
"""

from __future__ import annotations

import logging
import os
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

from pydantic import Field

from resolve.config import StrictModel

logger = logging.getLogger(__name__)


class ServerConfig(StrictModel):
    """One vLLM OpenAI-compatible server on one GPU."""

    model: str
    revision: str = Field(description="Pinned Hugging Face commit")
    served_model_name: str
    gpu: int = Field(ge=0)
    port: int = Field(gt=1024)
    dtype: str = "half"  # T4s have no bf16
    max_model_len: int = Field(gt=0)
    gpu_memory_utilization: float = Field(gt=0, le=0.95)
    max_num_seqs: int = Field(default=16, gt=0)
    tool_call_parser: str | None = Field(default=None, description="e.g. hermes for Qwen3")
    lora_modules: dict[str, str] = Field(
        default_factory=dict,
        description="Served adapter name -> adapter path ($VARS are expanded at launch)",
    )
    max_lora_rank: int = Field(default=16, gt=0)
    extra_args: list[str] = Field(default_factory=list)

    @property
    def request_model(self) -> str:
        """The model name requests should use: the adapter if one is served, else the base."""
        return next(iter(self.lora_modules), self.served_model_name)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def command(self, vllm: str) -> list[str]:
        cmd = [
            vllm, "serve", self.model,
            "--revision", self.revision,
            "--served-model-name", self.served_model_name,
            "--port", str(self.port),
            "--dtype", self.dtype,
            "--max-model-len", str(self.max_model_len),
            "--gpu-memory-utilization", str(self.gpu_memory_utilization),
            "--max-num-seqs", str(self.max_num_seqs),
            "--enable-prefix-caching",
            "--seed", "0",
        ]  # fmt: skip
        if self.tool_call_parser:
            cmd += ["--enable-auto-tool-choice", "--tool-call-parser", self.tool_call_parser]
        if self.lora_modules:
            cmd += ["--enable-lora", "--max-lora-rank", str(self.max_lora_rank), "--lora-modules"]
            cmd += [
                f"{name}={os.path.expandvars(path)}" for name, path in self.lora_modules.items()
            ]
        return cmd + self.extra_args


class ServersConfig(StrictModel):
    agent: ServerConfig
    user: ServerConfig
    startup_timeout_s: float = Field(default=1800, gt=0)


def wait_healthy(url: str, timeout_s: float, procs: list[subprocess.Popen[bytes]]) -> None:
    """Poll ``url`` until it answers 200, failing fast if a server process exits."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        for p in procs:
            if p.poll() is not None:
                raise RuntimeError(f"vLLM server exited early with code {p.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                if r.status == 200:
                    return
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            pass
        time.sleep(10)
    raise TimeoutError(f"{url} not healthy after {timeout_s:.0f}s")


def launch(config: ServersConfig, vllm: str, log_dir: Path) -> list[subprocess.Popen[bytes]]:
    """Start both servers and return their processes once both are healthy."""
    log_dir.mkdir(parents=True, exist_ok=True)
    procs: list[subprocess.Popen[bytes]] = []
    for role, server in (("agent", config.agent), ("user", config.user)):
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(server.gpu)}
        log = (log_dir / f"vllm-{role}.log").open("wb")
        logger.info("Starting %s server: %s", role, " ".join(server.command(vllm)))
        procs.append(subprocess.Popen(server.command(vllm), env=env, stdout=log, stderr=log))
    for server in (config.agent, config.user):
        wait_healthy(
            server.base_url.removesuffix("/v1") + "/health", config.startup_timeout_s, procs
        )
    logger.info("Both vLLM servers are healthy")
    return procs


def stop(procs: list[subprocess.Popen[bytes]], grace_s: float = 30) -> None:
    """Terminate servers so the Kaggle session doesn't idle on GPU quota."""
    for p in procs:
        if p.poll() is None:
            p.terminate()
    for p in procs:
        try:
            p.wait(timeout=grace_s)
        except subprocess.TimeoutExpired:
            p.kill()
