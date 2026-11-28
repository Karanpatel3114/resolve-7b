"""Each Glaive filter drops exactly what it should, and the report counts every stage."""

from __future__ import annotations

from typing import Any

from resolve.formats import ChatExample
from resolve.sft_data import GlaiveFilterConfig, filter_examples, report

CONFIG = GlaiveFilterConfig(
    min_chars=10, max_chars=5000, min_assistant_turns=1, output="unused", report="unused"
)
TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "parameters": {"type": "object", "properties": {"city": {}}, "required": ["city"]},
    },
}


def example(
    i: int, user: str = "Weather in Paris?", args: dict[str, Any] | None = None, **kw: Any
) -> ChatExample:
    call = {
        "id": "c",
        "type": "function",
        "function": {"name": kw.get("name", "get_weather"), "arguments": args or {"city": "Paris"}},
    }
    messages = kw.get("messages") or [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": user},
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "c", "content": '{"temp_c": 18}'},
        {"role": "assistant", "content": "It's 18°C in Paris."},
    ]
    return ChatExample(
        source="glaive", source_id=f"glaive:{i}", tools=kw.get("tools", [TOOL]), messages=messages
    )


def test_each_filter_drops_its_case() -> None:
    items = [
        example(0),  # kept
        ValueError("tool response without a call"),  # 1
        example(2, tools=[]),  # 2 no tools
        example(3, user="other", name="undeclared_tool"),  # 3 undeclared tool
        example(4, user="again", args={"country": "FR"}),  # 3 missing required argument
        example(5, user="x", messages=[{"role": "user", "content": "hi there, anyone?"}]),  # 4
        example(6, user="long " * 2000),  # 5 too long
        example(7),  # 6 duplicate of 0
        example(8, user="Weather in Rome?"),  # kept
    ]
    kept, stats = filter_examples(items, CONFIG)
    assert [ex.source_id for ex in kept] == ["glaive:0", "glaive:8"]
    assert stats == {
        "total": 9,
        "1_parse_or_convert_error": 1,
        "2_no_tools": 1,
        "3_invalid_call": 2,
        "4_no_final_assistant_turn": 1,
        "5_length": 1,
        "6_duplicate": 1,
        "kept": 2,
    }


def test_malformed_required_field_counts_as_invalid() -> None:
    bad_tool = {
        "type": "function",
        "function": {"name": "get_weather", "parameters": {"required": True}},
    }
    kept, stats = filter_examples([example(0, tools=[bad_tool])], CONFIG)
    assert not kept and stats["3_invalid_call"] == 1


def test_report_lists_every_stage() -> None:
    kept, stats = filter_examples([example(0), example(1, tools=[])], CONFIG)
    text = report(kept, stats, CONFIG)
    assert "| Dropped: no tools | 1 |" in text and "| **Kept** | **1** |" in text
    assert "`get_weather` (1)" in text
