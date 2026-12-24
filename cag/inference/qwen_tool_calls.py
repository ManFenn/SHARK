from __future__ import annotations

import json
import re
from typing import Any

TOOL_CALL_PATTERN = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
THINK_PATTERN = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


class MalformedToolCallError(ValueError):
    def __init__(self, raw_payload: str, cause: json.JSONDecodeError) -> None:
        self.raw_payload = raw_payload
        self.cause = cause
        super().__init__(
            f"Malformed tool-call JSON at line {cause.lineno}, column {cause.colno}: "
            f"{raw_payload}"
        )


def parse_qwen_tool_calls(text: str) -> tuple[list[dict[str, Any]], str]:
    """Parse Qwen tool-call tags into OpenAI-compatible function payloads."""

    calls: list[dict[str, Any]] = []
    for raw_payload in TOOL_CALL_PATTERN.findall(text):
        try:
            payload = json.loads(raw_payload)
        except json.JSONDecodeError as error:
            raise MalformedToolCallError(raw_payload, error) from error
        name = payload.get("name")
        arguments = payload.get("arguments", payload.get("parameters", {}))
        if not isinstance(name, str) or not isinstance(arguments, dict):
            raise ValueError(f"Invalid tool call payload: {payload!r}")
        calls.append({"name": name, "arguments": arguments})

    content = TOOL_CALL_PATTERN.sub("", text)
    content = THINK_PATTERN.sub("", content).strip()
    return calls, content
