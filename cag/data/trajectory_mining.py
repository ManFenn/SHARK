from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


def extract_tool_calls(
    messages: Iterable[dict[str, Any]],
    include_outcomes: bool = False,
) -> list[dict[str, Any]]:
    materialized = list(messages)
    responses = {
        message["tool_call_id"]: message.get("content")
        for message in materialized
        if message.get("role") == "tool" and message.get("tool_call_id")
    }
    calls: list[dict[str, Any]] = []
    for message in materialized:
        for call in message.get("tool_calls", []):
            function = call.get("function", {})
            arguments = function.get("arguments", "{}")
            try:
                arguments = json.loads(arguments)
            except (TypeError, json.JSONDecodeError):
                pass
            call_id = call.get("id")
            output = responses.get(call_id)
            succeeded = None if output is None else not _is_tool_error(output)
            record = {
                "name": function.get("name"),
                "arguments": arguments,
            }
            if include_outcomes:
                record.update(
                    {
                        "id": call_id,
                        "output": output,
                        "succeeded": succeeded,
                    }
                )
            calls.append(record)
    return calls


def mine_run(
    run_root: Path,
    success_threshold: float = 1.0,
    dataset_records: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    rollouts: list[dict[str, Any]] = []
    for result_path in sorted(run_root.glob("*.jsonl")):
        if result_path.name == "rollouts.jsonl":
            continue
        for line in result_path.read_text(encoding="utf-8").splitlines():
            result = json.loads(line)
            if "conversation_path" in result:
                continue
            condition = str(result["condition"])
            task_id = str(result["task_id"])
            scenario_name = str(result.get("scenario_name", task_id))
            conversation_path = (
                run_root
                / condition
                / "trajectories"
                / scenario_name
                / "conversation.json"
            )
            messages = (
                json.loads(conversation_path.read_text(encoding="utf-8"))
                if conversation_path.exists()
                else []
            )
            calls = extract_tool_calls(messages, include_outcomes=True)
            raw_pipeline = [
                call["name"]
                for call in calls
                if call["name"] and call["name"] != "end_conversation"
            ]
            successful_pipeline = [
                call["name"]
                for call in calls
                if call["name"]
                and call["name"] != "end_conversation"
                and call["succeeded"] is not False
            ]
            pipeline = canonicalize_pipeline(successful_pipeline)
            similarity = float(result.get("similarity", 0.0))
            minefield = float(result.get("minefield_similarity", 0.0))
            strict_success = (
                result.get("status") == "ok"
                and similarity >= success_threshold
                and minefield == 0.0
            )
            action_scores = _action_milestone_scores(
                result,
                (dataset_records or {}).get(task_id),
            )
            rollouts.append(
                {
                    "task_id": task_id,
                    "sample_index": result.get("sample_index", 0),
                    "scenario_name": scenario_name,
                    "condition": condition,
                    "model": result.get("model"),
                    "status": result.get("status"),
                    "similarity": similarity,
                    "milestone_similarity": float(
                        result.get("milestone_similarity", 0.0)
                    ),
                    "minefield_similarity": minefield,
                    "verified_success": strict_success,
                    "verified_action_success": (
                        strict_success
                        if action_scores is None
                        else result.get("status") == "ok"
                        and bool(action_scores)
                        and min(action_scores) >= 1.0
                        and minefield == 0.0
                    ),
                    "action_milestone_scores": action_scores,
                    "pipeline": pipeline,
                    "raw_pipeline": raw_pipeline,
                    "successful_pipeline": successful_pipeline,
                    "failed_tool_calls": [
                        call for call in calls if call["succeeded"] is False
                    ],
                    "removed_failed_calls": len(raw_pipeline)
                    - len(successful_pipeline),
                    "collapsed_repetitions": len(successful_pipeline)
                    - len(pipeline),
                    "tool_calls": calls,
                    "conversation_path": str(conversation_path),
                }
            )
    return rollouts


def canonicalize_pipeline(pipeline: Iterable[str]) -> list[str]:
    """Convert an instance trace into a pre-observation skill skeleton."""

    canonical: list[str] = []
    for skill in pipeline:
        if not canonical or canonical[-1] != skill:
            canonical.append(skill)
    return canonical


def _is_tool_error(output: Any) -> bool:
    return isinstance(output, str) and re.search(
        r"(?m)^\s*[A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception):\s",
        output,
    ) is not None


def mine_candidate_results(
    result_path: Path,
    success_threshold: float = 1.0,
) -> list[dict[str, Any]]:
    rollouts: list[dict[str, Any]] = []
    for line in result_path.read_text(encoding="utf-8").splitlines():
        result = json.loads(line)
        if result.get("execution_status") in {"duplicate", "skipped"}:
            continue
        raw_pipeline = list(result.get("pipeline", []))
        pipeline = canonicalize_pipeline(raw_pipeline)
        similarity = float(result.get("similarity", 0.0))
        minefield = float(result.get("minefield_similarity", 0.0))
        rollouts.append(
            {
                "task_id": result["task_id"],
                "condition": result.get("condition", "teacher-plan"),
                "model": result.get("model"),
                "teacher_model": result.get("teacher_model"),
                "status": result.get("execution_status"),
                "similarity": similarity,
                "milestone_similarity": float(
                    result.get("milestone_similarity", 0.0)
                ),
                "minefield_similarity": minefield,
                "verified_success": (
                    result.get("execution_status") == "ok"
                    and similarity >= success_threshold
                    and minefield == 0.0
                ),
                "pipeline": pipeline,
                "raw_pipeline": raw_pipeline,
                "collapsed_repetitions": len(raw_pipeline) - len(pipeline),
                "tool_calls": [],
                "source": "teacher_candidate",
            }
        )
    return rollouts


def summarize_rollouts(rollouts: Iterable[dict[str, Any]]) -> dict[str, Any]:
    rows = list(rollouts)
    successes = [row for row in rows if row["verified_success"]]
    action_successes = [
        row
        for row in rows
        if row.get("verified_action_success", row["verified_success"])
    ]
    rollouts_by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        rollouts_by_task[row["task_id"]].append(row)
    pipelines_by_task: dict[str, set[tuple[str, ...]]] = defaultdict(set)
    for row in successes:
        pipelines_by_task[row["task_id"]].add(tuple(row["pipeline"]))
    action_pipelines_by_task: dict[str, set[tuple[str, ...]]] = defaultdict(set)
    for row in action_successes:
        action_pipelines_by_task[row["task_id"]].add(tuple(row["pipeline"]))
    return {
        "rollouts": len(rows),
        "verified_successes": len(successes),
        "verified_success_rate": len(successes) / len(rows) if rows else 0.0,
        "verified_action_successes": len(action_successes),
        "verified_action_success_rate": (
            len(action_successes) / len(rows) if rows else 0.0
        ),
        "tasks_with_rollouts": len(rollouts_by_task),
        "tasks_with_verified_success": len(pipelines_by_task),
        "tasks_with_verified_action_success": len(action_pipelines_by_task),
        "observed_task_pass_rate": (
            len(pipelines_by_task) / len(rollouts_by_task)
            if rollouts_by_task
            else 0.0
        ),
        "observed_action_task_pass_rate": (
            len(action_pipelines_by_task) / len(rollouts_by_task)
            if rollouts_by_task
            else 0.0
        ),
        "min_rollouts_per_task": (
            min(map(len, rollouts_by_task.values())) if rollouts_by_task else 0
        ),
        "max_rollouts_per_task": (
            max(map(len, rollouts_by_task.values())) if rollouts_by_task else 0
        ),
        "tasks_with_multiple_success_pipelines": sum(
            len(pipelines) > 1 for pipelines in pipelines_by_task.values()
        ),
        "tasks_with_multiple_action_success_pipelines": sum(
            len(pipelines) > 1 for pipelines in action_pipelines_by_task.values()
        ),
        "unique_success_pipelines": sum(
            len(pipelines) for pipelines in pipelines_by_task.values()
        ),
        "unique_action_success_pipelines": sum(
            len(pipelines) for pipelines in action_pipelines_by_task.values()
        ),
    }


def _action_milestone_scores(
    result: dict[str, Any],
    record: dict[str, Any] | None,
) -> list[float] | None:
    if record is None:
        return None
    mapping = {
        int(index): float(value[1])
        for index, value in result.get("milestone_mapping", {}).items()
    }
    return [
        mapping.get(int(node["index"]), 0.0)
        for node in record["milestones"]["nodes"]
        if not _is_response_only_milestone(node)
    ]


def _is_response_only_milestone(node: dict[str, Any]) -> bool:
    summaries = node.get("target_summaries", [])
    if not summaries:
        return False
    for summary in summaries:
        if summary.get("database_namespace") != "SANDBOX":
            return False
        rows = summary.get("rows", [])
        if not rows:
            return False
        for row in rows:
            if (
                row.get("sender") != "AGENT"
                or row.get("recipient") != "USER"
                or "content" not in row
            ):
                return False
    return True
