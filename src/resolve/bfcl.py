"""BFCL subset: a general tool-calling regression check (before vs after training).

Uses Berkeley Function Calling Leaderboard data (Apache 2.0) at a pinned
commit: a seeded sample of the "simple" (one function offered) and "multiple"
(several offered, one is right) Python categories. Each question is sent once
through the same OpenAI-compatible client as everything else, and the reply's
tool call is checked BFCL-style: right function, every required argument,
no unknown arguments, each value among the allowed ones (``""`` = may be
omitted; ints accepted for floats; strings compared case- and
punctuation-insensitively). This approximates BFCL's AST checker; numbers are
for comparing our own checkpoints, not for the public leaderboard.

``python -m resolve.bfcl --config configs/eval/bfcl_subset.yaml --out <dir>``
(add ``--servers <serve config> --vllm <path>`` on Kaggle)
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import litellm
from pydantic import BaseModel, ConfigDict, Field

from resolve.clients import EndpointConfig
from resolve.config import StrictModel, load_config
from resolve.paths import DATA_DIR

logger = logging.getLogger(__name__)

BFCL_COMMIT = "6ea57973c7a6097fd7c5915698c54c17c5b1b6c8"
RAW = (
    "https://raw.githubusercontent.com/ShishirPatil/gorilla/"
    f"{BFCL_COMMIT}/berkeley-function-call-leaderboard/bfcl_eval/data"
)
CATEGORIES = {"simple": "BFCL_v4_simple_python.json", "multiple": "BFCL_v4_multiple.json"}
CACHE = DATA_DIR / "raw" / "bfcl"
TYPE_MAP = {"dict": "object", "float": "number", "tuple": "array", "any": "string"}


class BfclItem(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    category: str
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]]
    names: dict[str, str] = Field(description="OpenAI-safe tool name -> BFCL function name")
    ground_truth: list[dict[str, dict[str, list[Any]]]]


class BfclConfig(StrictModel):
    name: str
    per_category: int = Field(gt=0)
    seed: int
    agent: EndpointConfig
    concurrency: int = Field(default=16, gt=0)


def _fetch(name: str) -> list[dict[str, Any]]:
    path = CACHE / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(f"{RAW}/{name}", timeout=60) as r:
            path.write_bytes(r.read())
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _openai_schema(schema: Any) -> Any:
    """BFCL's Python-flavoured JSON schema -> standard JSON schema."""
    if isinstance(schema, dict):
        out = {k: _openai_schema(v) for k, v in schema.items()}
        if isinstance(out.get("type"), str):
            out["type"] = TYPE_MAP.get(out["type"], out["type"])
        return out
    if isinstance(schema, list):
        return [_openai_schema(v) for v in schema]
    return schema


def to_item(question: dict[str, Any], answer: dict[str, Any], category: str) -> BfclItem:
    tools, names = [], {}
    for fn in question["function"]:
        safe = re.sub(r"[^a-zA-Z0-9_-]", "_", fn["name"])
        names[safe] = fn["name"]
        tools.append({"type": "function", "function": {**_openai_schema(fn), "name": safe}})
    return BfclItem(
        id=question["id"],
        category=category,
        messages=question["question"][0],
        tools=tools,
        names=names,
        ground_truth=answer["ground_truth"],
    )


def load_subset(per_category: int, seed: int) -> list[BfclItem]:
    items: list[BfclItem] = []
    for category, name in CATEGORIES.items():
        questions = _fetch(name)
        answers = {a["id"]: a for a in _fetch(f"possible_answer/{name}")}
        chosen = sorted(
            random.Random(f"{seed}-{category}").sample(questions, per_category),
            key=lambda q: q["id"],
        )
        items += [to_item(q, answers[q["id"]], category) for q in chosen]
    return items


def _norm(value: Any) -> Any:
    if isinstance(value, str):
        return re.sub(r"[\s\W_]+", "", value.lower())
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, list | tuple):
        return [_norm(v) for v in value]
    if isinstance(value, dict):
        return {k: _norm(v) for k, v in value.items()}
    return value


def check_call(
    name: str, arguments: dict[str, Any], truth: dict[str, dict[str, list[Any]]]
) -> bool:
    """Does one tool call match one BFCL ground-truth entry?"""
    ((expected_name, allowed),) = truth.items()
    if name != expected_name or set(arguments) - set(allowed):
        return False
    for param, options in allowed.items():
        if param not in arguments:
            if "" not in options:
                return False
            continue
        if _norm(arguments[param]) not in [_norm(o) for o in options if o != ""]:
            return False
    return True


def score_reply(item: BfclItem, tool_calls: list[tuple[str, dict[str, Any]]]) -> bool:
    """Exactly one call, matching the (single) ground-truth function."""
    if len(tool_calls) != 1 or len(item.ground_truth) != 1:
        return False
    safe_name, arguments = tool_calls[0]
    return check_call(item.names.get(safe_name, safe_name), arguments, item.ground_truth[0])


def ask(endpoint: EndpointConfig, item: BfclItem) -> list[tuple[str, dict[str, Any]]]:
    response = litellm.completion(
        model=endpoint.litellm_model(),
        messages=item.messages,
        tools=item.tools,
        tool_choice="auto",
        **endpoint.litellm_args(),
    )
    calls = response.choices[0].message.tool_calls or []
    out = []
    for c in calls:
        try:
            out.append((c.function.name, json.loads(c.function.arguments or "{}")))
        except json.JSONDecodeError:
            out.append((c.function.name, {"__invalid_json__": c.function.arguments}))
    return out


def evaluate(
    config: BfclConfig, out_dir: Path, items: list[BfclItem] | None = None
) -> dict[str, Any]:
    items = items if items is not None else load_subset(config.per_category, config.seed)

    def one(item: BfclItem) -> dict[str, Any]:
        try:
            calls = ask(config.agent, item)
            return {
                "id": item.id,
                "category": item.category,
                "correct": score_reply(item, calls),
                "calls": calls,
                "error": None,
            }
        except Exception as exc:  # errors count as wrong, never skipped
            return {
                "id": item.id,
                "category": item.category,
                "correct": False,
                "calls": [],
                "error": repr(exc),
            }

    with ThreadPoolExecutor(config.concurrency) as pool:
        results = list(pool.map(one, items))
    summary: dict[str, Any] = {
        "name": config.name,
        "bfcl_commit": BFCL_COMMIT,
        "model": config.agent.model,
    }
    for category in CATEGORIES:
        rows = [r for r in results if r["category"] == category]
        summary[category] = {
            "n": len(rows),
            "accuracy": sum(r["correct"] for r in rows) / max(len(rows), 1),
        }
    summary["overall"] = {
        "n": len(results),
        "accuracy": sum(r["correct"] for r in results) / max(len(results), 1),
    }
    summary["errors"] = sum(r["error"] is not None for r in results)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "bfcl_results.jsonl").write_text("\n".join(json.dumps(r) for r in results) + "\n")
    (out_dir / "bfcl_metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    from resolve.run import quiet_tau2
    from resolve.vllm_servers import ServersConfig, launch, stop

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--servers")
    parser.add_argument("--vllm")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    quiet_tau2()
    config = load_config(args.config, BfclConfig)
    if args.servers is None:
        logger.info("%s", evaluate(config, args.out))
        return
    servers = load_config(args.servers, ServersConfig)
    procs = launch(servers, args.vllm, args.out / "vllm-logs")
    try:
        agent = config.agent.model_copy(
            update={"base_url": servers.agent.base_url, "model": servers.agent.served_model_name}
        )
        logger.info("%s", evaluate(config.model_copy(update={"agent": agent}), args.out))
    finally:
        stop(procs)


if __name__ == "__main__":
    main()
