"""Endpoint config maps to litellm; tau2 agent/user talk to an OpenAI-compatible server; fakes."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

import pytest
from pydantic import ValidationError
from tau2.data_model.message import AssistantMessage, UserMessage
from tau2.registry import registry

from resolve.clients import (
    EndpointConfig,
    FakeAgent,
    FakeUser,
    ScriptedToolCall,
    ScriptedTurn,
    ScriptExhaustedError,
    make_agent,
    make_user,
)
from resolve.rollout import run_episode


class StubServer:
    """A local OpenAI-compatible /v1/chat/completions that returns queued replies."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.replies: list[dict[str, Any]] = []
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                stub.requests.append(body)
                message = stub.replies.pop(0)
                payload = {
                    "id": "chatcmpl-1",
                    "object": "chat.completion",
                    "created": 0,
                    "model": body["model"],
                    "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                }
                data = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args: Any) -> None:
                return None

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@pytest.fixture
def stub() -> Iterator[StubServer]:
    server = StubServer()
    yield server
    server.server.shutdown()


def endpoint(url: str, **kwargs: Any) -> EndpointConfig:
    return EndpointConfig(model="test-model", base_url=url, num_retries=0, **kwargs)


def test_litellm_args_map_sampling_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_KEY", "secret")
    cfg = endpoint("http://x/v1", temperature=0.7, api_key_env="TEST_KEY")
    args = cfg.litellm_args()
    assert cfg.litellm_model() == "hosted_vllm/test-model"
    assert args["api_base"] == "http://x/v1"
    assert args["api_key"] == "secret"
    assert (args["temperature"], args["num_retries"]) == (0.7, 0)
    assert "seed" not in args  # tau2's orchestrator sets the per-trial seed
    assert "secret" not in str(cfg.public_settings())


def test_extra_body_reaches_the_server(stub: StubServer) -> None:
    env = registry.get_env_constructor("mock")()
    stub.replies.append({"role": "assistant", "content": "Hello."})
    no_think = {"chat_template_kwargs": {"enable_thinking": False}}
    agent = make_agent(endpoint(stub.url, extra_body=no_think), env)
    agent.generate_next_message(UserMessage(role="user", content="hi"), agent.get_init_state())
    assert stub.requests[0]["chat_template_kwargs"] == {"enable_thinking": False}


def test_agent_tool_call_round_trips_through_endpoint(stub: StubServer) -> None:
    env = registry.get_env_constructor("mock")()
    call = {"id": "c1", "type": "function", "function": {"name": "create_task", "arguments": "{}"}}
    call["function"]["arguments"] = json.dumps({"user_id": "user_1", "title": "Meeting"})
    stub.replies.append({"role": "assistant", "content": None, "tool_calls": [call]})

    agent = make_agent(endpoint(stub.url), env)
    state = agent.get_init_state()
    reply, _ = agent.generate_next_message(UserMessage(role="user", content="hi"), state)

    assert isinstance(reply, AssistantMessage)
    assert reply.tool_calls is not None
    assert reply.tool_calls[0].name == "create_task"
    assert reply.tool_calls[0].arguments == {"user_id": "user_1", "title": "Meeting"}
    sent = stub.requests[0]
    assert sent["model"] == "test-model"
    assert sent["messages"][0]["role"] == "system"
    assert "create_task" in {t["function"]["name"] for t in sent["tools"]}


def test_user_simulator_text_round_trips_through_endpoint(stub: StubServer) -> None:
    env = registry.get_env_constructor("mock")()
    task = registry.get_tasks_loader("mock")()[0]
    stub.replies.append({"role": "assistant", "content": "I need a task created."})

    user = make_user(endpoint(stub.url), env, task)
    state = user.get_init_state()
    msg = AssistantMessage(role="assistant", content="Hi! How can I help you today?")
    reply, _ = user.generate_next_message(msg, state)

    assert isinstance(reply, UserMessage)
    assert reply.content == "I need a task created."
    assert task.user_scenario.instructions in json.dumps(stub.requests[0]["messages"])


def test_fake_agent_replays_script_then_errors() -> None:
    agent = FakeAgent(
        [
            ScriptedTurn(tool_calls=(ScriptedToolCall(name="get_users"),)),
            ScriptedTurn(content="Done."),
        ]
    )
    state = agent.get_init_state()
    first, state = agent.generate_next_message(UserMessage(role="user", content="hi"), state)
    second, state = agent.generate_next_message(UserMessage(role="user", content="ok"), state)
    assert first.tool_calls is not None and first.tool_calls[0].name == "get_users"
    assert second.content == "Done." and not second.tool_calls
    with pytest.raises(ScriptExhaustedError):
        agent.generate_next_message(UserMessage(role="user", content="?"), state)


def test_fake_user_replays_lines_then_errors() -> None:
    user = FakeUser(["Please help.", "Thanks! ###STOP###"])
    state = user.get_init_state()
    msg = AssistantMessage(role="assistant", content="Hello")
    first, state = user.generate_next_message(msg, state)
    second, state = user.generate_next_message(msg, state)
    assert (first.content, second.content) == ("Please help.", "Thanks! ###STOP###")
    with pytest.raises(ScriptExhaustedError):
        user.generate_next_message(msg, state)


def test_trial_seed_reaches_the_model_server(stub: StubServer) -> None:
    stub.replies.append({"role": "assistant", "content": "Done."})
    task = registry.get_tasks_loader("mock")()[0]
    run_episode(
        "mock",
        task,
        lambda env: make_agent(endpoint(stub.url), env),
        lambda env, t: FakeUser(["Hi, I need help.", "###STOP###"]),
        seed=4242,
        agent_model="agent",
        user_model="fake",
    )
    assert stub.requests[0]["seed"] == 4242


def test_scripted_turn_needs_exactly_one_of_text_or_tools() -> None:
    with pytest.raises(ValidationError):
        ScriptedTurn()
    with pytest.raises(ValidationError):
        ScriptedTurn(content="x", tool_calls=(ScriptedToolCall(name="t"),))
