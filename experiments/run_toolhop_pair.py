#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
import time
from typing import Any, Sequence

from cag.data.toolhop_adapter import load_toolhop_records
from cag.execution.toolhop_agent import run_toolhop_record


def main() -> None:
    import httpx
    from openai import OpenAI

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8031/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--guidance", type=Path)
    parser.add_argument("--eaglet-plans", type=Path)
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Maximum safe tasks; 0 runs the complete audited-safe dataset.",
    )
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--task-id", action="append", default=[])
    parser.add_argument("--max-turns", type=int, default=9)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=20260718)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument(
        "--condition",
        choices=(
            "baseline",
            "oracle",
            "acil",
            "self-plan",
            "rewoo",
            "react",
            "gnn4taskplan",
            "awm",
            "tool-planner",
            "ace",
            "eaglet",
            "structure-unordered",
            "structure-independent",
            "structure-shuffled",
        ),
        action="append",
    )
    args = parser.parse_args()
    if (
        args.limit < 0
        or args.max_turns <= 0
        or args.max_tokens <= 0
        or args.num_shards <= 0
        or not 0 <= args.shard_index < args.num_shards
        or args.temperature < 0
    ):
        parser.error("Limits must be non-negative and execution bounds positive")
    if args.output.exists():
        parser.error(f"Refusing to append to existing output: {args.output}")

    records = load_toolhop_records(args.dataset)
    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    unsafe = set(map(str, audit["unsafe_task_ids"]))
    safe_records = [row for row in records if row["task_id"] not in unsafe]
    selected = select_records(safe_records, args.task_id, args.limit)
    selected = shard_records(selected, args.shard_index, args.num_shards)
    conditions = tuple(args.condition or ("baseline", "oracle"))
    eaglet_plans = load_eaglet_plans(args.eaglet_plans) if args.eaglet_plans else {}
    pipeline_conditions = {
        "acil",
        "self-plan",
        "rewoo",
        "gnn4taskplan",
        "structure-unordered",
        "structure-independent",
        "structure-shuffled",
    }
    text_conditions = {"awm", "tool-planner", "ace"}
    needs_pipeline_guidance = any(
        condition in pipeline_conditions for condition in conditions
    )
    needs_text_guidance = any(condition in text_conditions for condition in conditions)
    if needs_pipeline_guidance and needs_text_guidance:
        parser.error("Pipeline and textual methods require separate guidance artifacts")
    guidance = (
        load_guidance(args.guidance)
        if args.guidance and needs_pipeline_guidance
        else {}
    )
    acil_routing_usage = (
        load_acil_routing_usage(args.guidance)
        if args.guidance and "acil" in conditions
        else {}
    )
    online_planner_conditions = {"rewoo", "gnn4taskplan", "tool-planner", "ace"}
    online_planner_usage = (
        load_online_planner_usage(args.guidance)
        if args.guidance and any(
            condition in online_planner_conditions for condition in conditions
        )
        else {}
    )
    text_guidance = (
        load_text_guidance(args.guidance)
        if args.guidance and needs_text_guidance
        else {}
    )
    if any(condition in pipeline_conditions for condition in conditions) and not guidance:
        parser.error("The selected planner conditions require --guidance")
    if any(condition in text_conditions for condition in conditions) and not text_guidance:
        parser.error("The selected textual-memory conditions require --guidance")
    if "eaglet" in conditions and not eaglet_plans:
        parser.error("The eaglet condition requires --eaglet-plans")
    if "eaglet" in conditions:
        missing_eaglet = {
            str(record["task_id"]) for record in selected
        } - set(eaglet_plans)
        if missing_eaglet:
            parser.error(
                f"EAGLET artifact is missing selected tasks: {sorted(missing_eaglet)[:5]}"
            )
    client = OpenAI(
        api_key="EMPTY",
        base_url=args.base_url,
        http_client=httpx.Client(trust_env=False, timeout=7200.0),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for record in selected:
        for condition in conditions:
            started = time.perf_counter()
            eaglet_plan = eaglet_plans.get(str(record["task_id"]))
            if condition == "eaglet" and eaglet_plan is None:
                row = eaglet_planner_failure_row(
                    record,
                    model=args.model,
                    seed=args.seed,
                    enable_thinking=args.enable_thinking,
                    temperature=args.temperature,
                )
            else:
                row = run_toolhop_record(
                    client,
                    record,
                    model=args.model,
                    condition=condition,
                    guidance_pipeline=guidance.get(str(record["task_id"])),
                    guidance_text=text_guidance.get(str(record["task_id"])),
                    eaglet_plan=eaglet_plan,
                    max_turns=args.max_turns,
                    max_tokens=args.max_tokens,
                    seed=args.seed,
                    enable_thinking=args.enable_thinking,
                    temperature=args.temperature,
                )
            if condition == "acil":
                merge_acil_routing_usage(
                    row,
                    acil_routing_usage.get(str(record["task_id"])),
                )
            elif condition in online_planner_conditions:
                merge_online_planner_usage(
                    row,
                    online_planner_usage.get(str(record["task_id"])),
                    component=condition,
                )
            row["deployment_wall_seconds"] = time.perf_counter() - started
            rows.append(row)
            with args.output.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=True) + "\n")
    summary = summarize(rows, conditions)
    summary["decode_seed"] = args.seed
    summary["temperature"] = args.temperature
    summary_path = args.output.with_suffix(".summary.json")
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, sort_keys=True))


def select_records(
    records: Sequence[dict[str, Any]], task_ids: Sequence[str], limit: int
) -> list[dict[str, Any]]:
    by_id = {str(row["task_id"]): row for row in records}
    if task_ids:
        normalized = [
            task_id if task_id.startswith("toolhop_") else f"toolhop_{task_id}"
            for task_id in task_ids
        ]
        missing = set(normalized) - set(by_id)
        if missing:
            raise ValueError(f"Unknown or unsafe ToolHop tasks: {sorted(missing)}")
        return [by_id[task_id] for task_id in normalized]
    if limit == 0:
        return list(records)
    buckets = {
        hop_count: [
            row for row in records if len(row["pipeline"]) == hop_count
        ]
        for hop_count in (3, 4, 5, 6, 7)
    }
    selected = []
    bucket_index = 0
    while len(selected) < min(limit, len(records)):
        added = False
        for hop_count in buckets:
            if bucket_index < len(buckets[hop_count]):
                selected.append(buckets[hop_count][bucket_index])
                added = True
                if len(selected) == limit:
                    break
        if not added:
            break
        bucket_index += 1
    return selected


def shard_records(
    records: Sequence[dict[str, Any]], shard_index: int, num_shards: int
) -> list[dict[str, Any]]:
    if num_shards <= 0 or not 0 <= shard_index < num_shards:
        raise ValueError("Invalid ToolHop shard")
    return list(records[shard_index::num_shards])


def load_guidance(path: Path) -> dict[str, list[str]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    pipelines = payload.get("generated_pipelines")
    if not isinstance(pipelines, dict):
        raise ValueError("ToolHop guidance must contain generated_pipelines")
    result = {}
    for task_id, pipeline in pipelines.items():
        if not isinstance(pipeline, list) or not all(
            isinstance(action, str) for action in pipeline
        ):
            raise ValueError(f"Invalid ToolHop guidance pipeline: {task_id}")
        result[str(task_id)] = list(pipeline)
    return result


def load_acil_routing_usage(path: Path) -> dict[str, dict[str, int]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    timing = payload.get("timing", {})
    if not isinstance(timing, dict):
        return {}
    prompt = timing.get("pipeline_generation_prefill_tokens_by_task", {})
    completion = timing.get("pipeline_generation_action_tokens_by_task", {})
    if not prompt and not completion:
        return {}
    if not isinstance(prompt, dict) or not isinstance(completion, dict):
        raise ValueError("ACIL routing token maps must be dictionaries")
    if set(prompt) != set(completion):
        raise ValueError("ACIL routing prompt/action token task sets differ")
    return {
        str(task_id): {
            "prompt_tokens": int(prompt[task_id]),
            "completion_tokens": int(completion[task_id]),
        }
        for task_id in prompt
    }


def load_online_planner_usage(path: Path) -> dict[str, dict[str, int]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    predictions = payload.get("predictions")
    if not isinstance(predictions, list):
        return {}
    result = {}
    for prediction in predictions:
        if not isinstance(prediction, dict) or "task_id" not in prediction:
            raise ValueError("Planner prediction must contain a task_id")
        task_id = str(prediction["task_id"])
        if task_id in result:
            raise ValueError(f"Duplicate planner usage task: {task_id}")
        usage = prediction.get("usage")
        if not isinstance(usage, dict):
            continue
        result[task_id] = {
            "requests": int(usage.get("requests", 1) or 1),
            "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
            "completion_tokens": int(usage.get("completion_tokens", 0) or 0),
        }
    return result


def merge_acil_routing_usage(
    row: dict[str, Any], routing_usage: dict[str, int] | None
) -> None:
    if routing_usage is None:
        row["deployment_token_accounting_complete"] = False
        row["acil_routing_token_accounting"] = "missing"
        return
    executor_usage = row.get("usage") or {
        "prompt_tokens": int(row.get("prompt_tokens", 0) or 0),
        "completion_tokens": int(row.get("completion_tokens", 0) or 0),
    }
    planner_prompt = int(routing_usage.get("prompt_tokens", 0) or 0)
    planner_completion = int(routing_usage.get("completion_tokens", 0) or 0)
    row["prompt_tokens"] = int(row.get("prompt_tokens", 0) or 0) + planner_prompt
    row["completion_tokens"] = int(
        row.get("completion_tokens", 0) or 0
    ) + planner_completion
    row["usage"] = {
        "executor": executor_usage,
        "planner": {
            "prompt_tokens": planner_prompt,
            "completion_tokens": planner_completion,
        },
    }
    row["routing_invocations"] = 1
    row["deployment_token_accounting_complete"] = True
    row["acil_routing_token_accounting"] = "measured"


def merge_online_planner_usage(
    row: dict[str, Any],
    planner_usage: dict[str, int] | None,
    *,
    component: str,
) -> None:
    if planner_usage is None:
        row["deployment_token_accounting_complete"] = False
        row["online_planner_token_accounting"] = "missing"
        return
    executor_usage = row.get("usage") or {
        "requests": int(row.get("request_count", 0) or 0),
        "prompt_tokens": int(row.get("prompt_tokens", 0) or 0),
        "completion_tokens": int(row.get("completion_tokens", 0) or 0),
    }
    planner_prompt = int(planner_usage.get("prompt_tokens", 0) or 0)
    planner_completion = int(planner_usage.get("completion_tokens", 0) or 0)
    planner_requests = int(planner_usage.get("requests", 1) or 1)
    row["prompt_tokens"] = int(row.get("prompt_tokens", 0) or 0) + planner_prompt
    row["completion_tokens"] = int(
        row.get("completion_tokens", 0) or 0
    ) + planner_completion
    row["request_count"] = int(row.get("request_count", 0) or 0) + planner_requests
    row["usage"] = {
        "executor": executor_usage,
        "online_planner": {
            "component": component,
            "requests": planner_requests,
            "prompt_tokens": planner_prompt,
            "completion_tokens": planner_completion,
        },
    }
    row["deployment_token_accounting_complete"] = True
    row["online_planner_token_accounting"] = "measured"


def load_text_guidance(path: Path) -> dict[str, str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if "global_text" in payload:
        text = payload["global_text"]
        selected_ids = payload.get("selected_ids")
        if not isinstance(text, str) or not isinstance(selected_ids, list):
            raise ValueError(
                "ToolHop global textual guidance requires string global_text "
                "and list selected_ids"
            )
        normalized_ids = list(map(str, selected_ids))
        if len(normalized_ids) != len(set(normalized_ids)):
            raise ValueError("ToolHop global textual guidance has duplicate task IDs")
        return {task_id: text.strip() for task_id in normalized_ids}
    texts = payload.get("generated_texts", {})
    if not isinstance(texts, dict):
        raise ValueError("ToolHop textual guidance must contain generated_texts")
    result: dict[str, str] = {}
    for task_id, value in texts.items():
        if not isinstance(value, str):
            raise ValueError(f"Invalid ToolHop textual guidance: {task_id}")
        result[str(task_id)] = value.strip()
    return result


def load_eaglet_plans(path: Path) -> dict[str, str | None]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    result: dict[str, str | None] = {}
    for row in rows:
        task_id = str(row["task_id"])
        if task_id in result:
            raise ValueError(f"Duplicate EAGLET plan: {task_id}")
        plan = row.get("plan") if row.get("status") == "ok" else None
        if plan is not None and not isinstance(plan, str):
            raise ValueError(f"Invalid EAGLET plan: {task_id}")
        result[task_id] = plan.strip() if isinstance(plan, str) and plan.strip() else None
    if not result:
        raise ValueError("EAGLET plan artifact is empty")
    return result


def eaglet_planner_failure_row(
    record: dict[str, Any],
    *,
    model: str,
    seed: int,
    enable_thinking: bool,
    temperature: float,
) -> dict[str, Any]:
    error = "EAGLETPlannerError: generated plan did not satisfy the format contract"
    return {
        "task_id": record["task_id"],
        "native_id": record["native_id"],
        "condition": "eaglet",
        "model": model,
        "oracle_pipeline": record["pipeline"],
        "executed_pipeline": [],
        "environment_interactions": 0,
        "answer": record["answer"],
        "final_content": None,
        "answer_correct": False,
        "failed_tool_calls": 0,
        "turns": 0,
        "error": error,
        "planner_failure": True,
        "enable_thinking": enable_thinking,
        "temperature": temperature,
        "decode_seed": seed,
        "request_decode_seeds": [],
        "request_count": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "usage": {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0},
        "agent_framework": "native",
        "eaglet_plan": None,
        "messages": [],
    }


def summarize(
    rows: Sequence[dict[str, Any]], conditions: Sequence[str]
) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "protocol": "ToolHop-Safe-990 paired execution",
        "claim_scope": "transductive on-task adaptation",
        "generalization_claim": False,
        "tasks": len({row["task_id"] for row in rows}),
        "conditions": {
            condition: summarize_condition(
                [row for row in rows if row["condition"] == condition]
            )
            for condition in conditions
        },
    }
    paired = paired_summary(rows)
    if paired is not None:
        summary["paired"] = paired
    return summary


def summarize_condition(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    tool_calls = sum(len(row["executed_pipeline"]) for row in rows)
    failed_calls = sum(int(row["failed_tool_calls"]) for row in rows)
    deployment_times = [
        float(row["deployment_wall_seconds"])
        for row in rows
        if row.get("deployment_wall_seconds") is not None
    ]
    oracle_rows = [row for row in rows if row["condition"] == "oracle"]
    prompt_tokens = sum(int(row.get("prompt_tokens", 0) or 0) for row in rows)
    completion_tokens = sum(
        int(row.get("completion_tokens", 0) or 0) for row in rows
    )
    token_accounted_records = sum(
        "prompt_tokens" in row
        and "completion_tokens" in row
        and row.get("deployment_token_accounting_complete", True)
        for row in rows
    )
    summary = {
        "records": len(rows),
        "answer_accuracy": sum(bool(row["answer_correct"]) for row in rows)
        / max(1, len(rows)),
        "tool_calls": tool_calls,
        "mean_tool_calls": tool_calls / max(1, len(rows)),
        "failed_tool_calls": failed_calls,
        "failed_tool_call_rate": failed_calls / max(1, tool_calls),
        "errors": sum(row["error"] is not None for row in rows),
        "planner_failures": sum(bool(row.get("planner_failure")) for row in rows),
        "request_count": sum(int(row.get("request_count", 0) or 0) for row in rows),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "token_accounted_records": token_accounted_records,
        "token_accounting_complete": (
            token_accounted_records == len(rows) and bool(rows)
        ),
        "mean_prompt_tokens": prompt_tokens / max(1, len(rows)),
        "mean_completion_tokens": completion_tokens / max(1, len(rows)),
        "mean_total_tokens": (prompt_tokens + completion_tokens)
        / max(1, len(rows)),
    }
    if deployment_times:
        ordered_times = sorted(deployment_times)
        p95_index = min(
            len(ordered_times) - 1,
            max(0, math.ceil(0.95 * len(ordered_times)) - 1),
        )
        summary["deployment_time"] = {
            "definition": (
                "end-to-end deployed agent wall time per task; excludes model "
                "loading, data loading, training, and offline plan construction"
            ),
            "records": len(deployment_times),
            "mean_seconds": statistics.fmean(deployment_times),
            "median_seconds": statistics.median(deployment_times),
            "p95_seconds": ordered_times[p95_index],
            "total_seconds": sum(deployment_times),
        }
    if oracle_rows:
        summary["mean_ordered_pipeline_coverage"] = sum(
            ordered_pipeline_coverage(
                row["oracle_pipeline"], row["executed_pipeline"]
            )
            for row in oracle_rows
        ) / len(oracle_rows)
    return summary


def paired_summary(rows: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    by_task: dict[str, dict[str, dict[str, Any]]] = {}
    for row in rows:
        by_task.setdefault(str(row["task_id"]), {})[str(row["condition"])] = row
    pairs = [
        conditions
        for conditions in by_task.values()
        if {"baseline", "oracle"} <= set(conditions)
    ]
    if not pairs:
        return None

    def pair_counts(selected: Sequence[dict[str, dict[str, Any]]]) -> dict[str, int]:
        return {
            "both_correct": sum(
                pair["baseline"]["answer_correct"]
                and pair["oracle"]["answer_correct"]
                for pair in selected
            ),
            "baseline_only_correct": sum(
                pair["baseline"]["answer_correct"]
                and not pair["oracle"]["answer_correct"]
                for pair in selected
            ),
            "oracle_only_correct": sum(
                not pair["baseline"]["answer_correct"]
                and pair["oracle"]["answer_correct"]
                for pair in selected
            ),
            "neither_correct": sum(
                not pair["baseline"]["answer_correct"]
                and not pair["oracle"]["answer_correct"]
                for pair in selected
            ),
        }

    per_hop = {}
    for hop_count in sorted(
        {len(pair["oracle"]["oracle_pipeline"]) for pair in pairs}
    ):
        selected = [
            pair
            for pair in pairs
            if len(pair["oracle"]["oracle_pipeline"]) == hop_count
        ]
        counts = pair_counts(selected)
        per_hop[str(hop_count)] = {
            "tasks": len(selected),
            "baseline_accuracy": sum(
                pair["baseline"]["answer_correct"] for pair in selected
            )
            / len(selected),
            "oracle_accuracy": sum(
                pair["oracle"]["answer_correct"] for pair in selected
            )
            / len(selected),
            **counts,
        }
    counts = pair_counts(pairs)
    return {
        "tasks": len(pairs),
        **counts,
        "net_oracle_wins": (
            counts["oracle_only_correct"] - counts["baseline_only_correct"]
        ),
        "discordant_exact_p": exact_mcnemar_p(
            counts["baseline_only_correct"], counts["oracle_only_correct"]
        ),
        "by_hop_count": per_hop,
    }


def exact_mcnemar_p(baseline_only: int, oracle_only: int) -> float:
    discordant = baseline_only + oracle_only
    if discordant == 0:
        return 1.0
    tail = sum(
        math.comb(discordant, index)
        for index in range(min(baseline_only, oracle_only) + 1)
    ) / (2**discordant)
    return min(1.0, 2.0 * tail)


def ordered_pipeline_coverage(
    planned: Sequence[str], executed: Sequence[str]
) -> float:
    if not planned:
        return 0.0
    previous = [0] * (len(executed) + 1)
    for planned_action in planned:
        current = [0]
        for index, executed_action in enumerate(executed, start=1):
            current.append(
                previous[index - 1] + 1
                if planned_action == executed_action
                else max(previous[index], current[-1])
            )
        previous = current
    return previous[-1] / len(planned)


if __name__ == "__main__":
    main()
