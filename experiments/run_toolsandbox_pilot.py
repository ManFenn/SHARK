#!/usr/bin/env python3
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import signal
from typing import Any

from cag.data.identifiability import filter_identifiable_tasks
from cag.execution.toolsandbox_runner import run_toolsandbox_scenario
from cag.planning.eaglet_baseline import render_eaglet_guidance
from cag.planning.awm_baseline import render_awm_memory
from cag.planning.teacher_sampling import render_candidate_guidance


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--guidance-data", type=Path, required=True)
    parser.add_argument(
        "--condition",
        choices=(
            "no-plan",
            "self-plan",
            "eaglet",
            "awm",
            "gnn4taskplan",
            "tool-planner",
            "ace",
            "oracle",
            "random",
            "random-matched",
            "acil",
        ),
        required=True,
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8010/v1")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Append to a compatible partial output and skip completed task/sample pairs",
    )
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--samples-per-task", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--environment-seed", type=int, default=0)
    parser.add_argument("--decode-seed", type=int)
    parser.add_argument("--max-role-responses", type=int, default=64)
    parser.add_argument(
        "--scenario-timeout-seconds",
        type=int,
        help="Optional wall-clock timeout for one ToolSandbox scenario",
    )
    parser.add_argument(
        "--user-mode",
        choices=("auto", "deterministic-end", "model"),
        default="deterministic-end",
    )
    parser.add_argument(
        "--identifiable-only",
        action="store_true",
        help="Exclude planner inputs paired with conflicting oracle skill targets",
    )
    parser.add_argument(
        "--acil-metrics",
        type=Path,
        help="Metrics JSON containing generated_pipelines for the acil condition",
    )
    parser.add_argument(
        "--acil-guidance-style",
        choices=(
            "guarded",
            "guarded-stop",
            "guarded-reassess",
            "guarded-soft",
            "full-plan-prior",
            "toolhop-soft",
            "adaptive",
        ),
        default="guarded",
        help="Rendering style for the frozen ACIL pipeline; does not alter planning",
    )
    parser.add_argument(
        "--self-plan-data",
        type=Path,
        help="JSONL containing one successful self-generated pipeline per task",
    )
    parser.add_argument(
        "--eaglet-plan-data",
        type=Path,
        help="JSONL containing one successful EAGLET text plan per task",
    )
    parser.add_argument(
        "--awm-memory",
        type=Path,
        help="JSON artifact produced by induce_toolsandbox_awm.py",
    )
    parser.add_argument(
        "--gnn4taskplan-data",
        type=Path,
        help="JSONL pipelines produced by run_gnn4taskplan_toolsandbox.py",
    )
    parser.add_argument(
        "--tool-planner-data",
        type=Path,
        help="JSONL guidance produced by plan_toolsandbox_toolplanner.py",
    )
    parser.add_argument(
        "--ace-plan-data",
        type=Path,
        help="JSONL guidance produced by plan_toolsandbox_ace.py",
    )
    parser.add_argument(
        "--task-ids-from-metrics",
        type=Path,
        help="Metrics JSON whose selected split defines the exact evaluation set",
    )
    parser.add_argument(
        "--task-split",
        choices=("training", "validation", "heldout"),
        default="heldout",
        help="Metrics split selected by --task-ids-from-metrics",
    )
    args = parser.parse_args()
    if args.samples_per_task <= 0:
        parser.error("--samples-per-task must be positive")
    if args.temperature < 0:
        parser.error("--temperature must be non-negative")
    if args.scenario_timeout_seconds is not None and args.scenario_timeout_seconds <= 0:
        parser.error("--scenario-timeout-seconds must be positive")

    rows = [json.loads(line) for line in args.guidance_data.read_text().splitlines()]
    predictions = _load_plan_predictions(
        args.condition,
        args.acil_metrics,
        args.self_plan_data,
        args.eaglet_plan_data,
        args.awm_memory,
        args.gnn4taskplan_data,
        args.tool_planner_data,
        args.ace_plan_data,
    )
    if args.task_ids_from_metrics:
        selected = _select_tasks_from_metrics(
            rows, args.task_ids_from_metrics, args.task_split
        )
    else:
        selected = _select_smoke_tasks(
            rows,
            args.limit,
            require_single_turn=args.user_mode == "deterministic-end",
            require_identifiable=args.identifiable_only,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    _verify_or_write_manifest(
        args.output.parent / "task-manifest.json",
        [row["task_id"] for row in selected],
    )
    expected_keys = {
        (row["task_id"] + "_all_tools", sample_index)
        for row in selected
        for sample_index in range(args.samples_per_task)
    }
    completed = (
        _load_resume_rows(
            args.output,
            condition=args.condition,
            model=args.model,
            expected_keys=expected_keys,
        )
        if args.resume and args.output.exists()
        else []
    )
    completed_keys = {_result_key(row) for row in completed}
    newly_attempted = 0
    output_mode = "a" if args.resume and args.output.exists() else "w"
    with args.output.open(output_mode, encoding="utf-8") as handle:
        for row in selected:
            for sample_index in range(args.samples_per_task):
                task_id = row["task_id"] + "_all_tools"
                if (task_id, sample_index) in completed_keys:
                    continue
                scenario_name = (
                    task_id
                    if args.samples_per_task == 1
                    else f"{task_id}__sample_{sample_index:02d}"
                )
                result: dict[str, Any] = {
                    "task_id": task_id,
                    "condition": args.condition,
                    "model": args.model,
                    "sample_index": sample_index,
                }
                try:
                    guidance = _guidance_for_condition(
                        row,
                        args.condition,
                        predictions,
                        acil_guidance_style=args.acil_guidance_style,
                    )
                    with _scenario_timeout(args.scenario_timeout_seconds):
                        result.update(
                            run_toolsandbox_scenario(
                                task_id=task_id,
                                model_name=args.model,
                                base_url=args.base_url,
                                output_directory=args.output.parent / args.condition,
                                guidance=guidance,
                                user_mode=args.user_mode,
                                scenario_name=scenario_name,
                                temperature=args.temperature,
                                seed=args.environment_seed,
                                decode_seed=args.decode_seed,
                                max_role_responses=args.max_role_responses,
                            )
                        )
                    result["status"] = "ok"
                except Exception as error:
                    partial_result = getattr(error, "partial_result", None)
                    if isinstance(partial_result, dict):
                        result.update(partial_result)
                    result.update(
                        {
                            "status": "error",
                            "error": f"{type(error).__name__}: {error}",
                        }
                    )
                handle.write(json.dumps(result, ensure_ascii=True) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
                completed.append(result)
                completed_keys.add((task_id, sample_index))
                newly_attempted += 1

    valid = [row for row in completed if row["status"] == "ok"]
    mean_similarity = (
        sum(float(row["similarity"]) for row in valid) / len(valid) if valid else 0.0
    )
    print(
        json.dumps(
            {
                "condition": args.condition,
                "attempted": len(completed),
                "newly_attempted": newly_attempted,
                "resumed": args.resume,
                "completed": len(valid),
                "mean_similarity": mean_similarity,
                "environment_seed": args.environment_seed,
                "decode_seed": args.decode_seed,
                "temperature": args.temperature,
                "output": str(args.output),
            },
            sort_keys=True,
        )
    )


@contextmanager
def _scenario_timeout(seconds: int | None):
    if seconds is None:
        yield
        return

    def raise_timeout(_signum: int, _frame: Any) -> None:
        raise TimeoutError(f"ToolSandbox scenario exceeded {seconds} seconds")

    previous_handler = signal.signal(signal.SIGALRM, raise_timeout)
    previous_timer = signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, *previous_timer)
        signal.signal(signal.SIGALRM, previous_handler)


def _result_key(row: dict[str, Any]) -> tuple[str, int]:
    return str(row["task_id"]), int(row.get("sample_index", 0))


def _load_resume_rows(
    path: Path,
    *,
    condition: str,
    model: str,
    expected_keys: set[tuple[str, int]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(
                f"Cannot resume malformed JSONL at {path}:{line_number}"
            ) from error
        if row.get("condition") != condition or row.get("model") != model:
            raise ValueError(
                f"Cannot resume incompatible row at {path}:{line_number}"
            )
        key = _result_key(row)
        if key not in expected_keys:
            raise ValueError(
                f"Cannot resume unexpected task/sample {key!r} at {path}:{line_number}"
            )
        if key in seen:
            raise ValueError(
                f"Cannot resume duplicate task/sample {key!r} at {path}:{line_number}"
            )
        seen.add(key)
        rows.append(row)
    return rows


def _select_smoke_tasks(
    rows: list[dict[str, Any]],
    limit: int,
    require_single_turn: bool = False,
    require_identifiable: bool = False,
) -> list[dict[str, Any]]:
    if require_single_turn:
        rows = [row for row in rows if "SINGLE_USER_TURN" in row["categories"]]
    if require_identifiable:
        rows = filter_identifiable_tasks(rows)
    preferred = sorted(
        rows,
        key=lambda row: (
            "MULTIPLE_USER_TURN" in row["categories"],
            "MULTIPLE_TOOL_CALL" not in row["categories"],
            row.get("task_family", row["task_id"]),
            row["task_id"],
        ),
    )
    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()
    seen_signatures: set[tuple[str, ...]] = set()
    for row in preferred:
        signature = tuple(sorted(row.get("oracle_required_skills", ())))
        if signature in seen_signatures:
            continue
        selected.append(row)
        selected_ids.add(row["task_id"])
        seen_signatures.add(signature)
        if len(selected) == limit:
            return selected

    for row in preferred:
        if row["task_id"] in selected_ids:
            continue
        selected.append(row)
        if len(selected) == limit:
            break
    return selected


def _select_tasks_from_metrics(
    rows: list[dict[str, Any]], metrics_path: Path, split: str = "heldout"
) -> list[dict[str, Any]]:
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    split_key = f"{split}_task_ids"
    if split_key not in metrics:
        raise KeyError(f"Metrics file has no {split_key}")
    requested = [
        task_id.removesuffix("_all_tools")
        for task_id in metrics[split_key]
    ]
    by_id = {row["task_id"]: row for row in rows}
    missing = [task_id for task_id in requested if task_id not in by_id]
    if missing:
        raise KeyError(f"Held-out task IDs missing from guidance data: {missing}")
    return [by_id[task_id] for task_id in requested]


def _guidance_for_condition(
    row: dict[str, Any],
    condition: str,
    predictions: dict[str, list[str] | str | None] | str | None = None,
    acil_guidance_style: str = "guarded",
) -> str | None:
    if condition == "oracle":
        return str(row["oracle_guidance"])
    if condition == "random":
        return str(row["random_control_guidance"])
    if condition == "random-matched":
        return render_candidate_guidance(parse_random_control_pipeline(row))
    if condition == "eaglet":
        if predictions is None:
            raise ValueError("EAGLET predictions were not loaded")
        task_id = row["task_id"] + "_all_tools"
        return render_eaglet_guidance(str(predictions[task_id]))
    if condition == "awm":
        if not isinstance(predictions, str):
            raise ValueError("AWM workflow memory was not loaded")
        return predictions
    if condition in {"tool-planner", "ace"}:
        if predictions is None:
            raise ValueError(f"{condition} predictions were not loaded")
        task_id = row["task_id"] + "_all_tools"
        guidance = predictions[task_id]
        if not isinstance(guidance, str):
            raise TypeError(f"{condition} prediction must be rendered guidance")
        return guidance
    if condition in {"acil", "self-plan", "gnn4taskplan"}:
        if predictions is None:
            raise ValueError(f"{condition} predictions were not loaded")
        task_id = row["task_id"] + "_all_tools"
        if task_id not in predictions:
            raise KeyError(f"No {condition} pipeline for {task_id}")
        pipeline = predictions[task_id]
        if not isinstance(pipeline, list):
            raise TypeError(f"{condition} prediction must be a pipeline")
        return _render_acil_guidance(pipeline, style=acil_guidance_style)
    return None


def _load_plan_predictions(
    condition: str,
    metrics_path: Path | None,
    self_plan_path: Path | None,
    eaglet_plan_path: Path | None = None,
    awm_memory_path: Path | None = None,
    gnn4taskplan_path: Path | None = None,
    tool_planner_path: Path | None = None,
    ace_plan_path: Path | None = None,
) -> dict[str, list[str] | str | None] | str | None:
    if condition == "acil":
        if metrics_path is None:
            raise ValueError("--acil-metrics is required for the acil condition")
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        return metrics["generated_pipelines"]
    if condition == "self-plan":
        if self_plan_path is None:
            raise ValueError("--self-plan-data is required for the self-plan condition")
        rows = [
            json.loads(line)
            for line in self_plan_path.read_text(encoding="utf-8").splitlines()
        ]
        predictions = {
            str(row["task_id"]): [str(action) for action in row["pipeline"]]
            for row in rows
            if row.get("status") == "ok"
        }
        if len(predictions) != len(rows):
            raise ValueError("Every self-plan row must contain a successful pipeline")
        return predictions
    if condition == "eaglet":
        if eaglet_plan_path is None:
            raise ValueError(
                "--eaglet-plan-data is required for the eaglet condition"
            )
        rows = [
            json.loads(line)
            for line in eaglet_plan_path.read_text(encoding="utf-8").splitlines()
        ]
        predictions = {
            str(row["task_id"]): str(row["plan"])
            for row in rows
            if row.get("status") == "ok" and row.get("plan")
        }
        if len(predictions) != len(rows):
            raise ValueError("Every EAGLET row must contain a successful plan")
        return predictions
    if condition == "awm":
        if awm_memory_path is None:
            raise ValueError("--awm-memory is required for the awm condition")
        artifact = json.loads(awm_memory_path.read_text(encoding="utf-8"))
        workflows = artifact.get("workflows")
        if not isinstance(workflows, str):
            raise ValueError("AWM artifact has no workflows string")
        return render_awm_memory(workflows)
    if condition == "gnn4taskplan":
        if gnn4taskplan_path is None:
            raise ValueError(
                "--gnn4taskplan-data is required for the gnn4taskplan condition"
            )
        rows = [
            json.loads(line)
            for line in gnn4taskplan_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        predictions = {
            str(row["task_id"]): (
                [str(action) for action in row["pipeline"]]
                if row.get("status") == "ok" and row.get("pipeline")
                else None
            )
            for row in rows
        }
        return predictions
    if condition == "tool-planner":
        if tool_planner_path is None:
            raise ValueError(
                "--tool-planner-data is required for the tool-planner condition"
            )
        rows = [
            json.loads(line)
            for line in tool_planner_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        predictions = {
            str(row["task_id"]): str(row["guidance"])
            for row in rows
            if row.get("status") == "ok" and row.get("guidance")
        }
        if len(predictions) != len(rows):
            raise ValueError("Every Tool-Planner row must contain valid guidance")
        return predictions
    if condition == "ace":
        if ace_plan_path is None:
            raise ValueError("--ace-plan-data is required for the ace condition")
        rows = [
            json.loads(line)
            for line in ace_plan_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        predictions = {
            str(row["task_id"]): str(row["guidance"])
            for row in rows
            if row.get("status") == "ok" and row.get("guidance")
        }
        if len(predictions) != len(rows):
            raise ValueError("Every ACE row must contain valid guidance")
        return predictions
    return None


def _render_acil_guidance(pipeline: list[str], style: str = "guarded") -> str:
    return render_candidate_guidance(pipeline, style=style)


def parse_random_control_pipeline(row: dict[str, Any]) -> list[str]:
    guidance = str(row["random_control_guidance"])
    prefix = "Relevant skills:"
    line = next(
        (line for line in guidance.splitlines() if line.startswith(prefix)),
        None,
    )
    if line is None:
        raise ValueError("Random control guidance has no Relevant skills line")
    pipeline = [skill.strip() for skill in line[len(prefix) :].split(",")]
    pipeline = [skill for skill in pipeline if skill]
    if not pipeline:
        raise ValueError("Random control guidance has no skill names")
    available = set(map(str, row["available_tools"]))
    unknown = set(pipeline) - available
    if unknown:
        raise ValueError(f"Random control uses unavailable skills: {sorted(unknown)}")
    return pipeline


def _verify_or_write_manifest(path: Path, task_ids: list[str]) -> None:
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing != task_ids:
            raise ValueError(
                f"Task manifest mismatch at {path}: {existing!r} != {task_ids!r}"
            )
        return
    path.write_text(json.dumps(task_ids, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
