"""One chat format for everything we train on: OpenAI-style messages plus tool schemas.

Glaive conversations (SFT warm-up) and our own tau2 trajectories (rejection
sampling) are both converted to ``ChatExample``: a list of tool schemas in
OpenAI ``{"type": "function", "function": {...}}`` form and messages with
``user`` / ``assistant`` (text or ``tool_calls``) / ``tool`` roles. This is
exactly what vLLM serves and what Qwen3's chat template renders, so training
text and inference text come from the same template (see D-016).

``render`` applies a Jinja chat template (e.g. Qwen3's, from its tokenizer
config) without loading transformers, for tests and inspection.
"""

from __future__ import annotations

import json
from typing import Any, Literal

from jinja2.sandbox import ImmutableSandboxedEnvironment
from pydantic import BaseModel, ConfigDict, Field
from tau2.data_model.message import AssistantMessage, ToolMessage, UserMessage

from resolve.glaive import GlaiveConversation
from resolve.rollout import Trajectory

DEFAULT_SYSTEM = "You are a helpful assistant."


class ChatExample(BaseModel):
    """One training conversation in OpenAI chat format."""

    model_config = ConfigDict(frozen=True)

    source: Literal["glaive", "tau2"]
    source_id: str = Field(description="Traceable id, e.g. glaive:1234 or retail:5:trial2")
    tools: list[dict[str, Any]]
    messages: list[dict[str, Any]]

    @property
    def assistant_turns(self) -> int:
        return sum(1 for m in self.messages if m["role"] == "assistant")


def _function(schema: dict[str, Any]) -> dict[str, Any]:
    return {"type": "function", "function": schema}


def _tool_call(call_id: str, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


def glaive_turn_fixes(conv: GlaiveConversation) -> tuple[list[Any], int, int]:
    """Glaive messages with announce-then-call preambles dropped and text runs merged.

    tau2's policy is one action per turn (talk or call, never both), and a turn that
    only says "let me check" teaches the model to stop before calling. So an assistant
    text immediately followed by an assistant tool call loses the text, and consecutive
    assistant texts are joined. Returns (messages, preambles dropped, texts merged).
    """
    out: list[Any] = []
    dropped = merged = 0
    for m in conv.messages:
        prev = out[-1] if out else None
        if (
            prev is not None
            and prev.role == "assistant"
            and prev.tool_call is None
            and m.role == "assistant"
        ):
            if m.tool_call is not None:
                out[-1] = m
                dropped += 1
                continue
            out[-1] = prev.model_copy(update={"content": f"{prev.content}\n\n{m.content}".strip()})
            merged += 1
            continue
        out.append(m)
    return out, dropped, merged


def from_glaive(conv: GlaiveConversation, system: str = DEFAULT_SYSTEM) -> ChatExample:
    """Convert a parsed Glaive conversation. Each tool result answers the call before it."""
    messages: list[dict[str, Any]] = [{"role": "system", "content": system}]
    pending: tuple[str, str] | None = None  # (call id, tool name) awaiting a response
    fixed, _, _ = glaive_turn_fixes(conv)
    for i, m in enumerate(fixed):
        if m.role == "assistant" and m.tool_call is not None:
            pending = (f"call_{i}", m.tool_call.name)
            call = _tool_call(pending[0], m.tool_call.name, m.tool_call.arguments)
            messages.append({"role": "assistant", "content": "", "tool_calls": [call]})
        elif m.role == "tool":
            if pending is None:
                raise ValueError(f"glaive:{conv.index}: tool response without a call")
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": pending[0],
                    "name": pending[1],
                    "content": m.content,
                }
            )
            pending = None
        else:
            messages.append({"role": m.role, "content": m.content})
    return ChatExample(
        source="glaive",
        source_id=f"glaive:{conv.index}",
        tools=[_function(t) for t in conv.tools],
        messages=messages,
    )


def from_trajectory(
    trajectory: Trajectory, system_prompt: str, tools: list[dict[str, Any]]
) -> ChatExample:
    """Convert a tau2 conversation to the agent's view: its system prompt, tools and turns.

    ``system_prompt`` and ``tools`` are what the agent saw (tau2's ``LLMAgent.system_prompt``
    and ``[t.openai_schema for t in env.get_tools()]``).
    """
    messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    for m in trajectory.simulation_run().messages:
        if isinstance(m, UserMessage):
            messages.append({"role": "user", "content": m.content or ""})
        elif isinstance(m, AssistantMessage):
            if m.tool_calls:
                calls = [_tool_call(c.id, c.name, c.arguments) for c in m.tool_calls]
                messages.append(
                    {"role": "assistant", "content": m.content or "", "tool_calls": calls}
                )
            else:
                messages.append({"role": "assistant", "content": m.content or ""})
        elif isinstance(m, ToolMessage) and m.requestor == "assistant":
            messages.append({"role": "tool", "tool_call_id": m.id, "content": m.content or ""})
    return ChatExample(
        source="tau2",
        source_id=f"{trajectory.domain}:{trajectory.task_id}:trial{trajectory.trial}",
        tools=tools,
        messages=messages,
    )


def render(
    template: str,
    example: ChatExample,
    *,
    add_generation_prompt: bool = False,
    enable_thinking: bool = False,
) -> str:
    """Render ``example`` with a Hugging Face chat template (Jinja), as transformers would."""
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.filters["tojson"] = lambda v, indent=None: json.dumps(v, ensure_ascii=False, indent=indent)
    return env.from_string(template).render(
        messages=example.messages,
        tools=example.tools or None,
        add_generation_prompt=add_generation_prompt,
        enable_thinking=enable_thinking,
    )


ASSISTANT_START = "<|im_start|>assistant\n"
EMPTY_THINK = "<think>\n\n</think>\n\n"


class TurnPair(BaseModel):
    """One supervised example: the exact inference prompt and the reply to learn."""

    model_config = ConfigDict(frozen=True)

    source_id: str
    turn: int
    prompt: str
    completion: str


def turn_pairs(example: ChatExample, template: str) -> list[TurnPair]:
    """One (prompt, completion) pair per assistant turn, matching inference exactly (D-016).

    The prompt is the generation prompt vLLM builds for that turn (non-thinking mode,
    so it ends with an empty think block). The completion is that turn's assistant
    block as the template renders it, without any think block, ending in <|im_end|>.
    Training only on completions masks every prompt token. An assistant message that
    opens the conversation (tau2's fixed greeting, which the model never generated) is
    context only, never a target.
    """
    pairs: list[TurnPair] = []
    first = next((i for i, m in enumerate(example.messages) if m["role"] != "system"), None)
    for i, message in enumerate(example.messages):
        if message["role"] != "assistant" or i == first:
            continue
        before = example.model_copy(update={"messages": example.messages[:i]})
        upto = example.model_copy(update={"messages": example.messages[: i + 1]})
        prompt = render(template, before, add_generation_prompt=True, enable_thinking=False)
        full = render(template, upto, enable_thinking=False)
        block = full[full.rindex(ASSISTANT_START) + len(ASSISTANT_START) :]
        completion = block.removeprefix(EMPTY_THINK).rstrip("\n")
        if not prompt.endswith(ASSISTANT_START + EMPTY_THINK) or not completion.endswith(
            "<|im_end|>"
        ):
            raise ValueError(f"{example.source_id} turn {i}: unexpected template output")
        pairs.append(
            TurnPair(source_id=example.source_id, turn=i, prompt=prompt, completion=completion)
        )
    return pairs
