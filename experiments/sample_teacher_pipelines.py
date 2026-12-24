#!/usr/bin/env python3
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import time
from pathlib import Path

import httpx
from openai import OpenAI

from cag.planning.teacher_sampling import (
    add_diversity_context,
    add_outcome_context,
    build_teacher_prompt,
    parse_teacher_pipeline,
)
from run_toolsandbox_pilot import _select_smoke_tasks, _select_tasks_from_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample ToolSandbox teacher pipelines")
    parser.add_argument("--guidance-data", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8030/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timing-output", type=Path)
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--samples-per-task", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument(
        "--enable-thinking",
        action="store_true",
        help="Allow reasoning-mode output; disabled by default for JSON planning",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Concurrent tasks; samples within each task remain sequential",
    )
    parser.add_argument("--round-index", type=int, default=0)
    parser.add_argument("--sample-index-offset", type=int, default=0)
    parser.add_argument(
        "--prior-evaluations",
        type=Path,
        action="append",
        default=[],
        help="Earlier executor outcomes used for cross-round diversity context",
    )
    parser.add_argument("--max-prior-outcomes", type=int, default=16)
    parser.add_argument("--tool-contracts", type=Path)
    parser.add_argument(
        "--task-ids-from-metrics",
        type=Path,
        help="Metrics JSON whose selected split defines the exact planning set",
    )
    parser.add_argument(
        "--task-split",
        choices=("training", "validation", "heldout"),
        default="heldout",
    )
    parser.add_argument(
        "--identifiable-only",
        action="store_true",
        help="Exclude planner inputs paired with conflicting oracle skill targets",
    )
    parser.add_argument(
        "--dependency-aware",
        action="store_true",
        help="Ask the teacher to include state and argument prerequisites",
    )
    parser.add_argument(
        "--diversity-mode",
        choices=("iid", "sequential"),
        default="iid",
    )
    args = parser.parse_args()
    if (
        args.round_index < 0
        or args.sample_index_offset < 0
        or args.max_prior_outcomes <= 0
        or args.workers <= 0
        or args.max_tokens <= 0
    ):
        parser.error("Round, sample offset, and prior-outcome limit are invalid")

    rows = [json.loads(line) for line in args.guidance_data.read_text().splitlines()]
    if args.task_ids_from_metrics:
        selected = _select_tasks_from_metrics(
            rows, args.task_ids_from_metrics, args.task_split
        )
    else:
        selected = _select_smoke_tasks(
            rows,
            args.limit,
            require_single_turn=True,
            require_identifiable=args.identifiable_only,
        )
    contracts = (
        json.loads(args.tool_contracts.read_text(encoding="utf-8"))
        if args.tool_contracts
        else None
    )
    client = OpenAI(
        api_key="EMPTY",
        base_url=args.base_url,
        http_client=httpx.Client(trust_env=False),
    )
    prior_outcomes = load_prior_outcomes(args.prior_evaluations)
    def sample_task(row: dict[str, object]) -> list[dict[str, object]]:
        task_id = str(row["task_id"])
        if not task_id.endswith("_all_tools"):
            task_id += "_all_tools"
        available = set(row["available_tools"]) - {"end_conversation"}
        messages = build_teacher_prompt(
            str(row["task_text"]),
            sorted(available),
            contracts,
            dependency_aware=args.dependency_aware,
        )
        messages = add_outcome_context(
            messages,
            prior_outcomes.get(task_id, []),
            max_outcomes=args.max_prior_outcomes,
        )
        previous_pipelines: list[list[str]] = []
        results: list[dict[str, object]] = []
        for local_sample_index in range(args.samples_per_task):
            sample_index = args.sample_index_offset + local_sample_index
            sample_messages = (
                add_diversity_context(messages, previous_pipelines)
                if args.diversity_mode == "sequential"
                else messages
            )
            result: dict[str, object] = {
                "task_id": task_id,
                "task_text": row["task_text"],
                "sample_index": sample_index,
                "round_index": args.round_index,
                "teacher_model": args.model,
                "temperature": args.temperature,
                "contract_aware": contracts is not None,
                "dependency_aware": args.dependency_aware,
                "diversity_mode": args.diversity_mode,
                "enable_thinking": args.enable_thinking,
            }
            try:
                start = time.perf_counter()
                response = client.chat.completions.create(
                    model=args.model,
                    messages=sample_messages,
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                    extra_body={
                        "chat_template_kwargs": {
                            "enable_thinking": args.enable_thinking
                        }
                    },
                )
                result["planning_seconds"] = time.perf_counter() - start
                if response.usage:
                    result["prompt_tokens"] = response.usage.prompt_tokens
                    result["completion_tokens"] = response.usage.completion_tokens
                content = response.choices[0].message.content or ""
                result["raw_response"] = content
                pipeline = parse_teacher_pipeline(content, available)
                result["pipeline"] = pipeline
                previous_pipelines.append(pipeline)
                result["status"] = "ok"
            except Exception as error:
                result.update(
                    {
                        "status": "error",
                        "error": f"{type(error).__name__}: {error}",
                    }
                )
            results.append(result)
        return results

    sampling_started = time.perf_counter()
    if args.workers == 1:
        task_results = map(sample_task, selected)
    else:
        pool = ThreadPoolExecutor(max_workers=args.workers)
        task_results = pool.map(sample_task, selected)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    written_results: list[dict[str, object]] = []
    with args.output.open("w", encoding="utf-8") as handle:
        for results in task_results:
            for result in results:
                handle.write(json.dumps(result, ensure_ascii=True) + "\n")
                handle.flush()
                written_results.append(result)
    if args.workers > 1:
        pool.shutdown()
    sampling_wall_seconds = time.perf_counter() - sampling_started
    if args.timing_output is not None:
        timing = {
            "protocol": "teacher pipeline sampling from a preloaded model server",
            "model_load_included": False,
            "wall_seconds": sampling_wall_seconds,
            "request_seconds_sum": sum(
                float(row.get("planning_seconds", 0.0) or 0.0)
                for row in written_results
            ),
            "candidate_count": len(written_results),
            "successful_candidate_count": sum(
                row.get("status") == "ok" for row in written_results
            ),
            "task_count": len(selected),
            "candidates_per_task": args.samples_per_task,
            "workers": args.workers,
            "enable_thinking": args.enable_thinking,
            "prompt_tokens": sum(
                int(row.get("prompt_tokens", 0) or 0) for row in written_results
            ),
            "completion_tokens": sum(
                int(row.get("completion_tokens", 0) or 0)
                for row in written_results
            ),
        }
        args.timing_output.parent.mkdir(parents=True, exist_ok=True)
        args.timing_output.write_text(
            json.dumps(timing, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )


def load_prior_outcomes(paths: list[Path]) -> dict[str, list[dict[str, object]]]:
    by_task: dict[str, list[dict[str, object]]] = {}
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("execution_status", "ok") != "ok":
                continue
            task_id = str(row["task_id"])
            by_task.setdefault(task_id, []).append(row)
    return by_task


if __name__ == "__main__":
    main()
