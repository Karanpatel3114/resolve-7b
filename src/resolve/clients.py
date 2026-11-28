"""One way to call every model: an OpenAI-compatible endpoint, plus offline fakes.

Every system we evaluate (base, SFT, rejection-sampling, RL) and the user
simulator is served by vLLM's OpenAI-compatible server on Kaggle. This module
turns an ``EndpointConfig`` into tau2-bench's own ``LLMAgent`` and
``UserSimulator``, so prompts, tool schemas and turn-taking are exactly
tau2's, and only the model behind the URL changes.

``FakeAgent`` and ``FakeUser`` replay scripted turns, so rollouts and rewards
can be tested on the Mac with no model and no network.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator
from tau2.agent.base_agent import HalfDuplexAgent, ValidAgentInputMessage
from tau2.agent.llm_agent import LLMAgent
from tau2.data_model.message import AssistantMessage, Message, ToolCall, UserMessage
from tau2.data_model.tasks import Task
from tau2.environment.environment import Environment
from tau2.runner.build import user_tools_for_task
from tau2.user.user_simulator import UserSimulator
from tau2.user.user_simulator_base import HalfDuplexUser, ValidUserInputMessage

from resolve.config import StrictModel

# litellm's provider prefix for vLLM's OpenAI-compatible server.
LITELLM_PROVIDER = "hosted_vllm"


class EndpointConfig(StrictModel):
    """An OpenAI-compatible chat endpoint and its sampling settings."""

    model: str = Field(description="Served model name, as passed to vLLM --served-model-name.")
    base_url: str = Field(description="Server URL ending in /v1, e.g. http://localhost:8000/v1.")
    api_key_env: str | None = Field(
        default=None, description="Name of the env var holding the API key, if the server has one."
    )
    temperature: float = 0.0
    top_p: float = 1.0
    max_tokens: int = Field(default=1024, gt=0)
    timeout_s: float = Field(default=120.0, gt=0)
    num_retries: int = Field(default=2, ge=0)
    extra_body: dict[str, Any] = Field(
        default_factory=dict,
        description="Extra vLLM request fields, e.g. chat_template_kwargs to turn thinking off.",
    )

    def public_settings(self) -> dict[str, Any]:
        """Settings recorded with every trajectory (the API key itself is never stored)."""
        return self.model_dump(exclude={"api_key_env"})

    def litellm_model(self) -> str:
        return f"{LITELLM_PROVIDER}/{self.model}"

    def litellm_args(self) -> dict[str, Any]:
        """Keyword arguments for ``litellm.completion`` (what tau2 passes through)."""
        api_key = os.environ.get(self.api_key_env, "") if self.api_key_env else ""
        args: dict[str, Any] = {
            "api_base": self.base_url,
            "api_key": api_key or "EMPTY",
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "timeout": self.timeout_s,
            "num_retries": self.num_retries,
        }
        if self.extra_body:
            args["extra_body"] = dict(self.extra_body)
        return args


def make_agent(endpoint: EndpointConfig, environment: Environment) -> LLMAgent[Any]:
    """tau2's standard agent (its own system prompt and policy), backed by ``endpoint``."""
    return LLMAgent(
        tools=environment.get_tools(),
        domain_policy=environment.get_policy(),
        llm=endpoint.litellm_model(),
        llm_args=endpoint.litellm_args(),
    )


def make_user(endpoint: EndpointConfig, environment: Environment, task: Task) -> UserSimulator[Any]:
    """tau2's standard user simulator for ``task``, backed by ``endpoint``."""
    return UserSimulator(
        llm=endpoint.litellm_model(),
        instructions=str(task.user_scenario),
        tools=user_tools_for_task(environment, task),
        llm_args=endpoint.litellm_args(),
    )


# --------------------------------------------------------------------------
# Offline fakes
# --------------------------------------------------------------------------


class ScriptedToolCall(BaseModel):
    """One tool call in a scripted agent turn."""

    model_config = ConfigDict(frozen=True)

    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ScriptedTurn(BaseModel):
    """One scripted agent turn: either text for the user or tool calls, never both."""

    model_config = ConfigDict(frozen=True)

    content: str | None = None
    tool_calls: tuple[ScriptedToolCall, ...] = ()

    @model_validator(mode="after")
    def _text_xor_tools(self) -> ScriptedTurn:
        if (self.content is None) == (not self.tool_calls):
            raise ValueError("a turn has either content or tool_calls, not both or neither")
        return self


class _FakeState(BaseModel):
    turn: int = 0
    seen: list[Any] = Field(default_factory=list)


class ScriptExhaustedError(RuntimeError):
    """A fake was asked for more turns than its script has."""


class FakeAgent(HalfDuplexAgent[_FakeState]):
    """A tau2 agent that replays ``turns`` in order and records what it was sent."""

    def __init__(self, turns: Sequence[ScriptedTurn], tools: list[Any] | None = None) -> None:
        super().__init__(tools=tools or [], domain_policy="")
        self.turns = list(turns)

    def get_init_state(self, message_history: list[Message] | None = None) -> _FakeState:
        return _FakeState(seen=list(message_history or []))

    def generate_next_message(
        self, message: ValidAgentInputMessage, state: _FakeState
    ) -> tuple[AssistantMessage, _FakeState]:
        if state.turn >= len(self.turns):
            raise ScriptExhaustedError(f"FakeAgent script has only {len(self.turns)} turns")
        turn = self.turns[state.turn]
        tool_calls = [
            ToolCall(id=f"call_{state.turn}_{i}", name=c.name, arguments=c.arguments)
            for i, c in enumerate(turn.tool_calls)
        ]
        reply = AssistantMessage(
            role="assistant", content=turn.content, tool_calls=tool_calls or None
        )
        state.seen.append(message)
        state.turn += 1
        return reply, state

    def set_seed(self, seed: int) -> None:  # scripted: nothing to seed
        return None


class FakeUser(HalfDuplexUser[_FakeState]):
    """A tau2 user that replays ``lines`` in order.

    tau2's orchestrator ends the conversation when a line contains ###STOP###
    (or ###TRANSFER### / ###OUT-OF-SCOPE###), using its own stop check.
    """

    def __init__(self, lines: Sequence[str]) -> None:
        super().__init__(instructions=None, tools=None)
        self.lines = list(lines)

    def get_init_state(self, message_history: list[Message] | None = None) -> _FakeState:
        return _FakeState(seen=list(message_history or []))

    def generate_next_message(
        self, message: ValidUserInputMessage, state: _FakeState
    ) -> tuple[UserMessage, _FakeState]:
        if state.turn >= len(self.lines):
            raise ScriptExhaustedError(f"FakeUser script has only {len(self.lines)} lines")
        reply = UserMessage(role="user", content=self.lines[state.turn])
        state.seen.append(message)
        state.turn += 1
        return reply, state

    def set_seed(self, seed: int) -> None:  # scripted: nothing to seed
        return None
