"""vLLM launcher: command lines, health waits and shutdown, with no GPU and no vLLM."""

from __future__ import annotations

import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

import pytest

from resolve.clients import EndpointConfig
from resolve.run import EvalConfig, with_servers
from resolve.vllm_servers import ServerConfig, ServersConfig, stop, wait_healthy


def server(**overrides: Any) -> ServerConfig:
    base: dict[str, Any] = dict(
        model="Qwen/Qwen3-8B-AWQ",
        revision="abc123",
        served_model_name="agent",
        gpu=0,
        port=8000,
        max_model_len=16384,
        gpu_memory_utilization=0.9,
        tool_call_parser="hermes",
    )
    return ServerConfig(**{**base, **overrides})


def test_command_pins_revision_and_enables_tool_calls() -> None:
    cmd = server().command("/venv/bin/vllm")
    assert cmd[:3] == ["/venv/bin/vllm", "serve", "Qwen/Qwen3-8B-AWQ"]
    joined = " ".join(cmd)
    assert "--revision abc123" in joined and "--dtype half" in joined
    assert "--enable-auto-tool-choice --tool-call-parser hermes" in joined
    assert "--tool-call-parser" not in " ".join(server(tool_call_parser=None).command("vllm"))


def test_wait_healthy_returns_once_server_answers() -> None:
    class Ok(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.end_headers()

        def log_message(self, *args: Any) -> None:
            return None

    httpd = HTTPServer(("127.0.0.1", 0), Ok)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        wait_healthy(f"http://127.0.0.1:{httpd.server_address[1]}/health", 5, [])
    finally:
        httpd.shutdown()


def test_wait_healthy_fails_fast_when_server_exits() -> None:
    dead = subprocess.Popen([sys.executable, "-c", "raise SystemExit(3)"])
    dead.wait()
    with pytest.raises(RuntimeError, match="exited early with code 3"):
        wait_healthy("http://127.0.0.1:9/health", 60, [dead])


def test_stop_terminates_running_servers() -> None:
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    stop([proc], grace_s=5)
    assert proc.poll() is not None


def test_with_servers_points_endpoints_at_local_servers() -> None:
    endpoint = EndpointConfig(model="placeholder", base_url="http://unused/v1")
    cfg = EvalConfig(
        name="x", domains=["mock"], split="all", trials=1, seed=0, agent=endpoint, user=endpoint
    )
    servers = ServersConfig(agent=server(), user=server(served_model_name="user", gpu=1, port=8001))
    pointed = with_servers(cfg, servers)
    assert (pointed.agent.model, pointed.agent.base_url) == ("agent", "http://127.0.0.1:8000/v1")
    assert (pointed.user.model, pointed.user.base_url) == ("user", "http://127.0.0.1:8001/v1")


def test_lora_adapters_are_served_and_requested_by_name(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OUT", "/kaggle/working/results")
    srv = server(lora_modules={"sft": "$OUT/sft-8b/adapter"})
    cmd = " ".join(srv.command("vllm"))
    assert (
        "--enable-lora --max-lora-rank 16 --lora-modules sft=/kaggle/working/results/sft-8b/adapter"
        in cmd
    )
    assert srv.request_model == "sft" and server().request_model == "agent"
