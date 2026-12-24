#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", type=Path, action="append", required=True)
    parser.add_argument("--executor", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if len(args.candidate) != len(args.executor):
        parser.error("Candidate and executor inputs must be paired")

    batches = [
        (candidate, read_json(candidate), executor, read_jsonl(executor))
        for candidate, executor in zip(args.candidate, args.executor, strict=True)
    ]
    rows, report = build_outcomes(batches)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True, sort_keys=True) + "\n")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    report["output"] = str(args.output.resolve())
    report["output_sha256"] = hashlib.sha256(args.output.read_bytes()).hexdigest()
    args.report.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, sort_keys=True))


def build_outcomes(
    batches: Sequence[
        tuple[Path, Mapping[str, Any], Path, Sequence[Mapping[str, Any]]]
    ],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    outcomes = []
    runs = []
    positive_tasks = set()
    positive_pipelines = set()
    for round_index, (candidate_path, candidate, executor_path, executor) in enumerate(
        batches, start=1
    ):
        pipelines = candidate.get("generated_pipelines")
        if not isinstance(pipelines, dict):
            raise ValueError("ToolHop candidate lacks generated_pipelines")
        selected = list(map(str, candidate.get("selected_ids", [])))
        by_task = {str(row["task_id"]): row for row in executor}
        if set(by_task) != set(selected) or len(executor) != len(selected):
            raise ValueError("ToolHop executor rows differ from candidate selection")
        guided_successes = 0
        for task_id in selected:
            execution = by_task[task_id]
            if execution.get("condition") != "acil":
                raise ValueError("ToolHop reward requires the acil condition")
            pipeline = pipelines.get(task_id)
            if not isinstance(pipeline, list) or not pipeline:
                raise ValueError(f"Missing ToolHop candidate pipeline: {task_id}")
            execution_ok = execution.get("error") is None
            reward = float(execution_ok and bool(execution.get("answer_correct")))
            guided_successes += int(reward > 0.0)
            if reward > 0.0:
                positive_tasks.add(task_id)
                positive_pipelines.add((task_id, tuple(map(str, pipeline))))
            outcomes.append(
                {
                    "rollout_id": f"toolhop-r{round_index}:{task_id}",
                    "task_id": task_id,
                    "pipeline": list(map(str, pipeline)),
                    "reward": reward,
                    "reward_source": "ToolHop frozen-executor answer correctness",
                    "execution_status": "ok" if execution_ok else "error",
                    "failed_tool_calls": int(execution.get("failed_tool_calls", 0)),
                    "answer_correct": bool(execution.get("answer_correct")),
                }
            )
        runs.append(
            {
                "candidate": str(candidate_path.resolve()),
                "candidate_sha256": hashlib.sha256(
                    candidate_path.read_bytes()
                ).hexdigest(),
                "executor": str(executor_path.resolve()),
                "executor_sha256": hashlib.sha256(
                    executor_path.read_bytes()
                ).hexdigest(),
                "guided_successes": guided_successes,
                "tasks": len(selected),
            }
        )
    return outcomes, {
        "protocol": "ToolHop teacher proposals rewarded by frozen-executor answer correctness",
        "claim_scope": "transductive on-task adaptation",
        "generalization_claim": False,
        "reference_pipeline_used_as_target": False,
        "records": len(outcomes),
        "positive_records": sum(row["reward"] > 0.0 for row in outcomes),
        "positive_tasks": len(positive_tasks),
        "unique_positive_task_pipelines": len(positive_pipelines),
        "runs": runs,
    }


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


if __name__ == "__main__":
    main()
