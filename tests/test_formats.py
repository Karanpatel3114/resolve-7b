"""Conversions to OpenAI chat format render correctly through Qwen3's own chat template."""

from __future__ import annotations

from pathlib import Path

import pytest
from tau2.agent.llm_agent import AGENT_INSTRUCTION, SYSTEM_PROMPT
from tau2.registry import registry

from resolve.clients import FakeAgent, FakeUser, ScriptedToolCall, ScriptedTurn
from resolve.formats import from_glaive, from_trajectory, glaive_turn_fixes, render
from resolve.glaive import parse_record
from resolve.rollout import run_episode

TEMPLATE = (Path(__file__).parent / "fixtures" / "qwen3" / "chat_template.jinja").read_text()

GLAIVE = {
    "system": 'SYSTEM: You are a helpful assistant with access to the following functions. Use them if required -\n{"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}',
    "chat": 'USER: Weather in Paris?\n\n\nASSISTANT: <functioncall> {"name": "get_weather", "arguments": \'{"city": "Paris"}\'} <|endoftext|>\n\n\nFUNCTION RESPONSE: {"temp_c": 18}\n\n\nASSISTANT: It\'s 18°C. <|endoftext|>',
}


def test_glaive_converts_to_openai_messages() -> None:
    ex = from_glaive(parse_record(7, GLAIVE))
    assert ex.source_id == "glaive:7" and ex.tools[0]["function"]["name"] == "get_weather"
    roles = [m["role"] for m in ex.messages]
    assert roles == ["system", "user", "assistant", "tool", "assistant"]
    call = ex.messages[2]["tool_calls"][0]
    assert call["function"] == {"name": "get_weather", "arguments": {"city": "Paris"}}
    assert ex.messages[3]["tool_call_id"] == call["id"]
    assert ex.assistant_turns == 2


def test_glaive_renders_in_qwen3_tool_format() -> None:
    text = render(TEMPLATE, from_glaive(parse_record(7, GLAIVE)))
    assert text.startswith("<|im_start|>system\nYou are a helpful assistant.\n\n# Tools")
    assert '<tools>\n{"type": "function", "function": {"name": "get_weather"' in text
    assert (
        '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>' in text
    )
    assert '<|im_start|>user\n<tool_response>\n{"temp_c": 18}\n</tool_response><|im_end|>' in text
    assert text.rstrip().endswith("It's 18°C.<|im_end|>")


def test_generation_prompt_in_non_thinking_mode_has_empty_think_block() -> None:
    ex = from_glaive(parse_record(7, GLAIVE))
    prompt = ex.model_copy(update={"messages": ex.messages[:2]})
    text = render(TEMPLATE, prompt, add_generation_prompt=True, enable_thinking=False)
    assert text.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")


def test_tool_response_without_call_is_rejected() -> None:
    bad = {"system": GLAIVE["system"], "chat": 'USER: hi\n\n\nFUNCTION RESPONSE: {"x": 1}'}
    with pytest.raises(ValueError, match="without a call"):
        from_glaive(parse_record(1, bad))


def test_tau2_trajectory_converts_from_the_agents_view() -> None:
    task = next(t for t in registry.get_tasks_loader("mock")() if t.id == "create_task_1")
    call = ScriptedToolCall(name="create_task", arguments={"user_id": "user_1", "title": "Meeting"})
    traj = run_episode(
        "mock",
        task,
        lambda env: FakeAgent(
            [ScriptedTurn(tool_calls=(call,)), ScriptedTurn(content="Done.")], tools=env.get_tools()
        ),
        lambda env, t: FakeUser(["Create 'Meeting' for user_1.", "###STOP###"]),
        seed=0,
        trial=2,
        agent_model="fake",
        user_model="fake",
    )
    env = registry.get_env_constructor("mock")()
    system = SYSTEM_PROMPT.format(
        domain_policy=env.get_policy(), agent_instruction=AGENT_INSTRUCTION
    )
    ex = from_trajectory(traj, system, [t.openai_schema for t in env.get_tools()])

    assert ex.source_id == "mock:create_task_1:trial2"
    assert [m["role"] for m in ex.messages] == [
        "system",
        "assistant",
        "user",
        "assistant",
        "tool",
        "assistant",
        "user",
    ]
    assert ex.messages[4]["tool_call_id"] == ex.messages[3]["tool_calls"][0]["id"]
    text = render(TEMPLATE, ex)
    assert "<policy>" in text and '"name": "create_task"' in text
    assert '{"name": "create_task", "arguments": {"user_id": "user_1", "title": "Meeting"}}' in text


def test_announce_then_call_preamble_is_dropped_and_texts_merged() -> None:
    record = {
        "system": GLAIVE["system"],
        "chat": "USER: Weather in Paris?\n\n\nASSISTANT: Sure, let me check. <|endoftext|>\n\n\n"
        'ASSISTANT: <functioncall> {"name": "get_weather", "arguments": \'{"city": "Paris"}\'} <|endoftext|>\n\n\n'
        'FUNCTION RESPONSE: {"temp_c": 18}\n\n\nASSISTANT: It\'s 18°C. <|endoftext|>\n\n\nASSISTANT: Anything else? <|endoftext|>',
    }
    conv = parse_record(9, record)
    _, dropped, merged = glaive_turn_fixes(conv)
    ex = from_glaive(conv)
    assert (dropped, merged) == (1, 1)
    assert [m["role"] for m in ex.messages] == ["system", "user", "assistant", "tool", "assistant"]
    assert "tool_calls" in ex.messages[2] and ex.messages[2]["content"] == ""
    assert ex.messages[4]["content"] == "It's 18°C.\n\nAnything else?"
