"""Glaive function-calling v2 (Apache 2.0): download at a pinned revision and parse.

Each record has a ``system`` string (a fixed preamble followed by zero or more
JSON function schemas) and a ``chat`` string with ``USER:``, ``ASSISTANT:`` and
``FUNCTION RESPONSE:`` turns. Assistant tool calls look like
``<functioncall> {"name": ..., "arguments": '{...}'}``: the arguments are
usually a JSON string wrapped in single quotes, sometimes a plain object.

``parse_record`` turns one record into a typed ``GlaiveConversation`` or raises
``GlaiveParseError``; nothing is guessed. Filtering is a separate step (M3.3).

``uv run python -m resolve.glaive`` downloads the file (light, Mac).
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import urllib.request
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from resolve.paths import DATA_DIR

logger = logging.getLogger(__name__)

GLAIVE_REPO = "glaiveai/glaive-function-calling-v2"
GLAIVE_REVISION = "e7f4b6456019f5d8bcb991ef0dd67d8ff23221ac"
GLAIVE_FILE = "glaive-function-calling-v2.json"
GLAIVE_SHA256 = "e9b5d671812b5ca2fbd7b625a37d5c99a19576c37252cdc806defe256aea6dad"
RAW_PATH = DATA_DIR / "raw" / "glaive" / GLAIVE_FILE
URL = f"https://huggingface.co/datasets/{GLAIVE_REPO}/resolve/{GLAIVE_REVISION}/{GLAIVE_FILE}"

END = "<|endoftext|>"
TURN = re.compile(r"^(USER|ASSISTANT|FUNCTION RESPONSE):", re.MULTILINE)
QUOTED_ARGS = re.compile(
    r'^\{\s*"name"\s*:\s*"([^"]+)"\s*,\s*"arguments"\s*:\s*\'(.*)\'\s*\}$', re.S
)


class GlaiveParseError(ValueError):
    """A record that doesn't match Glaive's documented format."""


class ToolCall(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    arguments: dict[str, Any]


class Message(BaseModel):
    model_config = ConfigDict(frozen=True)

    role: Literal["user", "assistant", "tool"]
    content: str = ""
    tool_call: ToolCall | None = None


class GlaiveConversation(BaseModel):
    model_config = ConfigDict(frozen=True)

    index: int = Field(description="Position in the source file, for traceability")
    tools: list[dict[str, Any]] = Field(description="JSON function schemas from the system prompt")
    messages: list[Message]


def parse_tools(system: str) -> list[dict[str, Any]]:
    """Decode the JSON function schemas that follow the system preamble."""
    start = system.find("{")
    if start < 0:
        return []
    decoder, tools, pos = json.JSONDecoder(), [], start
    while pos < len(system):
        while pos < len(system) and system[pos].isspace():
            pos += 1
        if pos >= len(system):
            break
        try:
            obj, pos = decoder.raw_decode(system, pos)
        except json.JSONDecodeError as exc:
            raise GlaiveParseError(f"bad function schema: {exc}") from exc
        if not isinstance(obj, dict) or "name" not in obj:
            raise GlaiveParseError("function schema without a name")
        tools.append(obj)
    return tools


def parse_call(text: str) -> ToolCall:
    """Parse the text after ``<functioncall>``."""
    body = text.strip()
    quoted = QUOTED_ARGS.match(body)
    try:
        if quoted:
            name, raw_args = quoted.group(1), quoted.group(2)
            args = json.loads(raw_args) if raw_args.strip() else {}
        else:
            obj = json.loads(body)
            name, args = obj["name"], obj.get("arguments", {})
            if isinstance(args, str):
                args = json.loads(args) if args.strip() else {}
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise GlaiveParseError(f"bad function call: {body[:80]!r}") from exc
    if not isinstance(args, dict):
        raise GlaiveParseError("function arguments are not an object")
    return ToolCall(name=name, arguments=args)


def parse_chat(chat: str) -> list[Message]:
    """Split a chat string into user, assistant and tool messages."""
    marks = list(TURN.finditer(chat))
    if not marks or chat[: marks[0].start()].strip():
        raise GlaiveParseError("chat doesn't start with a turn marker")
    messages: list[Message] = []
    for mark, nxt in zip(marks, [*marks[1:], None], strict=True):
        text = chat[mark.end() : nxt.start() if nxt else len(chat)].replace(END, "").strip()
        role = mark.group(1)
        if role == "USER":
            messages.append(Message(role="user", content=text))
        elif role == "FUNCTION RESPONSE":
            messages.append(Message(role="tool", content=text))
        elif text.startswith("<functioncall>"):
            call = parse_call(text.removeprefix("<functioncall>"))
            messages.append(Message(role="assistant", tool_call=call))
        else:
            messages.append(Message(role="assistant", content=text))
    return messages


def parse_record(index: int, record: dict[str, str]) -> GlaiveConversation:
    return GlaiveConversation(
        index=index, tools=parse_tools(record["system"]), messages=parse_chat(record["chat"])
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(path: Path = RAW_PATH) -> Path:
    """Download the pinned file (atomically) unless a verified copy exists."""
    if path.exists() and sha256(path) == GLAIVE_SHA256:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    logger.info("Downloading %s", URL)
    with urllib.request.urlopen(URL, timeout=600) as response, partial.open("wb") as f:
        while block := response.read(1 << 20):
            f.write(block)
    if sha256(partial) != GLAIVE_SHA256:
        partial.unlink()
        raise ValueError("Glaive download failed its SHA-256 check")
    partial.replace(path)
    return path


def load(path: Path = RAW_PATH) -> Iterator[GlaiveConversation | GlaiveParseError]:
    """Yield every record parsed, or the error explaining why it couldn't be."""
    records = json.loads(path.read_text(encoding="utf-8"))
    for i, record in enumerate(records):
        try:
            yield parse_record(i, record)
        except GlaiveParseError as exc:
            yield GlaiveParseError(f"record {i}: {exc}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    stats: Counter[str] = Counter()
    for item in load(fetch()):
        stats["parse_error" if isinstance(item, GlaiveParseError) else "parsed"] += 1
    logger.info("Glaive v2 @ %s: %s", GLAIVE_REVISION[:8], dict(stats))
