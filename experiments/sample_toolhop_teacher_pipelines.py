#!/usr/bin/env python3
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import time
from typing import Any

from cag.planning.teacher_sampling import parse_teacher_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample ToolHop teacher plans with a user-supplied prompt")
    parser.add_argument("--guidance-data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--prompt-file", type=Path, required=True,
        help="JSON chat messages with task and tool placeholders",
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8040/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--round-index", type=int, required=True)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20260719)
    parser.add_argument(
        "--retry-from",
        type=Path,
        help="Retry only failed candidates from a previous sampling artifact",
    )
    args = parser.parse_args()
    if (
        args.round_index < 0
        or args.temperature < 0.0
        or args.max_tokens <= 0
        or args.workers <= 0
    ):
        parser.error("Invalid ToolHop teacher sampling parameter")
    if args.output.exists():
        parser.error(f"Refusing to overwrite {args.output}")

    try:
        prompt = load_prompt_messages(args.prompt_file)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    rows = read_jsonl(args.guidance_data)
    previous = None
    previous_by_id: dict[str, dict[str, Any]] = {}
    rows_to_sample = rows
    if args.retry_from is not None:
        previous = json.loads(args.retry_from.read_text(encoding="utf-8"))
        validate_retry_source(previous, rows)
        previous_by_id = {
            str(candidate["task_id"]): candidate
            for candidate in previous["candidates"]
        }
        failed_ids = {
            str(candidate["task_id"])
            for candidate in previous["candidates"]
            if candidate.get("status") != "ok"
        }
        rows_to_sample = [
            row for row in rows if str(row["task_id"]) in failed_ids
        ]
    import httpx
    from openai import OpenAI

    client = OpenAI(
        api_key="EMPTY",
        base_url=args.base_url,
        http_client=httpx.Client(trust_env=False, timeout=7200.0),
    )

    def sample(row: dict[str, Any]) -> dict[str, Any]:
        contracts = {str(tool["name"]): dict(tool) for tool in row["available_tools"]}
        available = set(contracts)
        result: dict[str, Any] = {
            "task_id": str(row["task_id"]),
            "task_text": str(row["task_text"]),
            "round_index": args.round_index,
            "teacher_model": args.model,
            "temperature": args.temperature,
        }
        try:
            started = time.perf_counter()
            messages = render_prompt_messages(
                prompt, row, contracts, previous_by_id.get(str(row["task_id"]))
            )
            response = client.chat.completions.create(
                model=args.model,
                messages=messages,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                seed=args.seed + args.round_index,
            )
            result["planning_seconds"] = time.perf_counter() - started
            content = response.choices[0].message.content or ""
            result["raw_response"] = content
            result["pipeline"] = parse_teacher_pipeline(content, available)
            result["status"] = "ok"
        except Exception as error:
            result["status"] = "error"
            result["error"] = f"{type(error).__name__}: {error}"
        return result

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        sampled_candidates = list(pool.map(sample, rows_to_sample))
    candidates = merge_retry_candidates(previous, sampled_candidates, rows)
    valid = [row for row in candidates if row["status"] == "ok"]
    payload = {
        "protocol": "ToolHop teacher proposal with an external prompt",
        "claim_scope": "transductive on-task adaptation",
        "generalization_claim": False,
        "round_index": args.round_index,
        "selected_ids": [str(row["task_id"]) for row in rows],
        "generated_pipelines": {
            str(row["task_id"]): list(row["pipeline"]) for row in valid
        },
        "candidate_count": len(candidates),
        "valid_candidate_count": len(valid),
        "candidates": candidates,
    }
    if args.retry_from is not None:
        payload["retry_from"] = str(args.retry_from.resolve())
        payload["retried_candidate_count"] = len(sampled_candidates)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "candidate_count": len(candidates),
                "valid_candidate_count": len(valid),
                "output": str(args.output),
            },
            sort_keys=True,
        )
    )


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def validate_retry_source(
    previous: dict[str, Any], rows: list[dict[str, Any]]
) -> None:
    selected_ids = [str(row["task_id"]) for row in rows]
    if previous.get("selected_ids") != selected_ids:
        raise ValueError("Retry source selected_ids do not match guidance data")
    candidates = previous.get("candidates")
    if not isinstance(candidates, list):
        raise ValueError("Retry source is missing candidates")
    candidate_ids = [str(candidate.get("task_id")) for candidate in candidates]
    if len(candidate_ids) != len(set(candidate_ids)) or set(candidate_ids) != set(
        selected_ids
    ):
        raise ValueError("Retry source candidates do not match selected_ids")


def merge_retry_candidates(
    previous: dict[str, Any] | None,
    sampled: list[dict[str, Any]],
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if previous is None:
        return sampled
    combined = {
        str(candidate["task_id"]): candidate for candidate in previous["candidates"]
    }
    combined.update({str(candidate["task_id"]): candidate for candidate in sampled})
    return [combined[str(row["task_id"])] for row in rows]


PROMPT_FIELDS = re.compile(
    r"\{\{(task|available_tools|previous_response|parser_error)\}\}"
)


def load_prompt_messages(path: Path) -> list[dict[str, str]]:
    messages = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(messages, list) or not messages:
        raise ValueError("--prompt-file must contain a nonempty JSON message array")
    fields = set()
    for message in messages:
        if (
            not isinstance(message, dict)
            or set(message) != {"role", "content"}
            or message["role"] not in ("system", "user", "assistant")
            or not isinstance(message["content"], str)
        ):
            raise ValueError("Each prompt message must have a valid role and text content")
        fields.update(PROMPT_FIELDS.findall(message["content"]))
    if not {"task", "available_tools"} <= fields:
        raise ValueError("Prompt messages must include {{task}} and {{available_tools}}")
    return messages


def render_prompt_messages(
    messages: list[dict[str, str]],
    row: dict[str, Any],
    contracts: dict[str, dict[str, Any]],
    previous: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    previous = previous or {}
    values = {
        "task": str(row["task_text"]),
        "available_tools": json.dumps(
            [contracts[name] for name in sorted(contracts)], ensure_ascii=False
        ),
        "previous_response": str(previous.get("raw_response", "")),
        "parser_error": str(previous.get("error", "")),
    }
    return [
        {
            "role": message["role"],
            "content": PROMPT_FIELDS.sub(
                lambda match: values[match[1]], message["content"]
            ),
        }
        for message in messages
    ]


if __name__ == "__main__":
    main()
