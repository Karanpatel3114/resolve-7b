"""BFCL-style checking rules, schema conversion, and a round trip through a stub server."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

from resolve.bfcl import BfclConfig, check_call, evaluate, score_reply, to_item
from resolve.clients import EndpointConfig

QUESTION = {
    "id": "simple_python_0",
    "question": [[{"role": "user", "content": "Area of a triangle with base 10 and height 5?"}]],
    "function": [{"name": "geometry.triangle_area", "description": "Area", "parameters": {
        "type": "dict", "properties": {"base": {"type": "integer"}, "height": {"type": "float"},
                                       "unit": {"type": "string"}}, "required": ["base", "height"]}}],
}  # fmt: skip
ANSWER = {
    "id": "simple_python_0",
    "ground_truth": [
        {"geometry.triangle_area": {"base": [10], "height": [5.0], "unit": ["units", ""]}}
    ],
}
TRUTH = ANSWER["ground_truth"][0]


def test_schema_and_names_become_openai_safe() -> None:
    item = to_item(QUESTION, ANSWER, "simple")
    fn = item.tools[0]["function"]
    assert (
        fn["name"] == "geometry_triangle_area"
        and item.names["geometry_triangle_area"] == "geometry.triangle_area"
    )
    assert (
        fn["parameters"]["type"] == "object"
        and fn["parameters"]["properties"]["height"]["type"] == "number"
    )


def test_check_call_rules() -> None:
    assert check_call(
        "geometry.triangle_area", {"base": 10, "height": 5}, TRUTH
    )  # int ok for float, unit optional
    assert check_call("geometry.triangle_area", {"base": 10, "height": 5, "unit": "Units"}, TRUTH)
    assert not check_call("geometry.triangle_area", {"base": 10}, TRUTH)  # missing required
    assert not check_call("geometry.triangle_area", {"base": 11, "height": 5}, TRUTH)  # wrong value
    assert not check_call(
        "geometry.triangle_area", {"base": 10, "height": 5, "color": "red"}, TRUTH
    )  # unknown arg
    assert not check_call("other", {"base": 10, "height": 5}, TRUTH)


def test_reply_needs_exactly_one_call() -> None:
    item = to_item(QUESTION, ANSWER, "simple")
    good = ("geometry_triangle_area", {"base": 10, "height": 5})
    assert (
        score_reply(item, [good])
        and not score_reply(item, [])
        and not score_reply(item, [good, good])
    )


def test_round_trip_through_a_stub_server(tmp_path: Path) -> None:
    calls = [{"id": "c", "type": "function",
              "function": {"name": "geometry_triangle_area", "arguments": json.dumps({"base": 10, "height": 5})}}]  # fmt: skip

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert body["tools"][0]["function"]["name"] == "geometry_triangle_area"
            payload = {"id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
                       "choices": [{"index": 0, "finish_reason": "tool_calls",
                                    "message": {"role": "assistant", "content": None, "tool_calls": calls}}],
                       "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}  # fmt: skip
            data = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args: Any) -> None:
            return None

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        endpoint = EndpointConfig(
            model="m", base_url=f"http://127.0.0.1:{httpd.server_address[1]}/v1", num_retries=0
        )
        cfg = BfclConfig(name="t", per_category=1, seed=0, agent=endpoint, concurrency=2)
        summary = evaluate(cfg, tmp_path, items=[to_item(QUESTION, ANSWER, "simple")])
    finally:
        httpd.shutdown()
    assert summary["simple"] == {"n": 1, "accuracy": 1.0} and summary["errors"] == 0
    assert (tmp_path / "bfcl_metrics.json").is_file()
