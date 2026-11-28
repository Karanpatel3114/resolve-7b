"""SFT data: turn pairs match inference exactly, the greeting is never a target, sampling is seeded."""

from __future__ import annotations

import gzip
from pathlib import Path

import pytest

from resolve.config import load_config
from resolve.formats import ChatExample, turn_pairs
from resolve.train.sft import DataSource, SFTSettings, build_pairs

TEMPLATE = (Path(__file__).parent / "fixtures" / "qwen3" / "chat_template.jinja").read_text()
TOOL = {
    "type": "function",
    "function": {"name": "lookup", "parameters": {"type": "object", "properties": {}}},
}


def example(i: int, greeting: bool = False) -> ChatExample:
    call = {"id": "c1", "type": "function", "function": {"name": "lookup", "arguments": {"q": i}}}
    messages = [{"role": "system", "content": "You are a helpful assistant."}]
    if greeting:
        messages.append({"role": "assistant", "content": "Hi! How can I help you today?"})
    messages += [
        {"role": "user", "content": f"Question {i}?"},
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "c1", "content": '{"answer": 1}'},
        {"role": "assistant", "content": f"The answer to {i} is 1."},
    ]
    return ChatExample(source="glaive", source_id=f"glaive:{i}", tools=[TOOL], messages=messages)


def test_pairs_are_inference_prompt_plus_reply() -> None:
    pairs = turn_pairs(example(1), TEMPLATE)
    assert [p.turn for p in pairs] == [2, 4]
    for p in pairs:
        assert p.prompt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
        assert p.completion.endswith("<|im_end|>") and "<think>" not in p.completion
    assert pairs[0].completion.startswith('<tool_call>\n{"name": "lookup"')
    assert (
        "<tool_response>" in pairs[1].prompt
        and pairs[1].completion == "The answer to 1 is 1.<|im_end|>"
    )


def test_opening_greeting_is_context_not_target() -> None:
    pairs = turn_pairs(example(2, greeting=True), TEMPLATE)
    assert all("Hi! How can I help" not in p.completion for p in pairs)
    assert "Hi! How can I help" in pairs[0].prompt


def write_examples(path: Path, n: int) -> None:
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for i in range(n):
            f.write(example(i).model_dump_json() + "\n")


def settings(path: Path, **kw: object) -> SFTSettings:
    base = load_config("configs/train/sft_8b.yaml", SFTSettings)
    return base.model_copy(
        update={
            "sources": [DataSource(path=str(path), conversations=5, turns_per_conversation=1)],
            **kw,
        }
    )


def test_build_pairs_is_seeded_and_samples_one_turn_per_conversation(tmp_path: Path) -> None:
    write_examples(tmp_path / "ex.jsonl.gz", 20)
    a = build_pairs(settings(tmp_path / "ex.jsonl.gz"), TEMPLATE)
    b = build_pairs(settings(tmp_path / "ex.jsonl.gz"), TEMPLATE)
    c = build_pairs(settings(tmp_path / "ex.jsonl.gz", seed=99), TEMPLATE)
    assert a == b and a != c
    assert len(a) == 5 and len({p.source_id for p in a}) == 5


@pytest.mark.parametrize("name", ["sft_8b", "sft_1p7b"])
def test_train_configs_load(name: str) -> None:
    cfg = load_config(f"configs/train/{name}.yaml", SFTSettings)
    assert cfg.revision and cfg.lora.r > 0 and cfg.batch_size * cfg.grad_accum == 16
