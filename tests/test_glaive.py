"""Glaive v2 records parse into typed conversations; malformed ones are rejected, not guessed."""

from __future__ import annotations

import pytest

from resolve.glaive import GlaiveParseError, parse_call, parse_record, parse_tools

SYSTEM = """SYSTEM: You are a helpful assistant with access to the following functions. Use them if required -
{
    "name": "get_weather",
    "description": "Get the weather",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
}

{
    "name": "get_time",
    "description": "Get the time",
    "parameters": {"type": "object", "properties": {}}
}"""

CHAT = """USER: What's the weather in Paris?


ASSISTANT: <functioncall> {"name": "get_weather", "arguments": '{"city": "Paris"}'} <|endoftext|>


FUNCTION RESPONSE: {"temp_c": 18}


ASSISTANT: It's 18°C in Paris. <|endoftext|>


USER: And the time?


ASSISTANT: <functioncall> {"name": "get_time", "arguments": {}} <|endoftext|>
"""


def test_record_parses_into_tools_and_messages() -> None:
    conv = parse_record(3, {"system": SYSTEM, "chat": CHAT})
    assert conv.index == 3
    assert [t["name"] for t in conv.tools] == ["get_weather", "get_time"]
    assert [m.role for m in conv.messages] == [
        "user", "assistant", "tool", "assistant", "user", "assistant",
    ]  # fmt: skip
    assert conv.messages[1].tool_call is not None
    assert conv.messages[1].tool_call.arguments == {"city": "Paris"}
    assert conv.messages[2].content == '{"temp_c": 18}'
    assert conv.messages[3].content == "It's 18°C in Paris."
    assert conv.messages[5].tool_call is not None and conv.messages[5].tool_call.name == "get_time"


def test_system_without_functions_has_no_tools() -> None:
    assert (
        parse_tools("SYSTEM: You are a helpful assistant, with no access to external functions.")
        == []
    )


def test_both_argument_styles_parse() -> None:
    quoted = parse_call(' {"name": "f", "arguments": \'{"a": 1, "b": [2, 3]}\'} ')
    plain = parse_call('{"name": "f", "arguments": {\n  "a": 1\n}}')
    assert quoted.arguments == {"a": 1, "b": [2, 3]} and plain.arguments == {"a": 1}


@pytest.mark.parametrize(
    "bad",
    [
        '{"name": "f", "arguments": \'{"a": "unterminated}\'}',
        '{"name": "f", "arguments": \'["not", "an", "object"]\'}',
        '{"arguments": {}}',
    ],
)
def test_malformed_calls_raise(bad: str) -> None:
    with pytest.raises(GlaiveParseError):
        parse_call(bad)


def test_chat_must_start_with_a_turn() -> None:
    with pytest.raises(GlaiveParseError):
        parse_record(0, {"system": SYSTEM, "chat": "hello USER: hi"})
