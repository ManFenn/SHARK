#!/usr/bin/env python3
from __future__ import annotations

import argparse
from contextlib import contextmanager
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import signal
import time
from typing import Any

from cag.execution.toolsandbox_runner import run_toolsandbox_scenario
from cag.planning.teacher_sampling import render_candidate_guidance


class _ScenarioTimeoutInterrupt(BaseException):
    pass


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8010/v1")
    parser.add_argument(
        "--additional-base-url",
        action="append",
        default=[],
        help="Additional equivalent executor endpoint used for round-robin jobs",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timing-output", type=Path)
    parser.add_argument("--task-ids-from-metrics", type=Path)
    parser.add_argument("--task-split", default="training")
    parser.add_argument("--condition-label", default="teacher-plan")
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Concurrent isolated ToolSandbox rollouts",
    )
    parser.add_argument(
        "--scenario-timeout-seconds",
        type=int,
        default=360,
        help="Abort one stalled ToolSandbox rollout after this many seconds",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Append only candidates not already present in the output JSONL",
    )
    parser.add_argument(
        "--prior-evaluations",
        type=Path,
        action="append",
        default=[],
        help="Earlier rounds whose task/pipeline pairs must not be executed again",
    )
    parser.add_argument(
        "--reexecute-prior-duplicates",
        action="store_true",
        help=(
            "Freshly execute candidates even when the same task/pipeline appeared "
            "in a prior round; intended for post-fit head evaluation"
        ),
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.scenario_timeout_seconds < 1:
        parser.error("--scenario-timeout-seconds must be positive")

    candidates = [
        json.loads(line) for line in args.candidates.read_text().splitlines()
    ]
    if args.task_ids_from_metrics is not None:
        manifest = json.loads(args.task_ids_from_metrics.read_text(encoding="utf-8"))
        key = f"{args.task_split}_task_ids"
        if key not in manifest:
            parser.error(f"Task manifest does not contain {key}")
        selected_task_ids = set(map(str, manifest[key]))
        available_task_ids = {str(row["task_id"]) for row in candidates}
        missing_task_ids = selected_task_ids - available_task_ids
        if missing_task_ids:
            parser.error(
                f"Task manifest contains {len(missing_task_ids)} IDs absent from candidates"
            )
        candidates = [
            row for row in candidates if str(row["task_id"]) in selected_task_ids
        ]
    prior = [
        row
        for path in args.prior_evaluations
        for row in _read_jsonl(path)
    ]
    prior_keys = _prior_pipeline_keys(prior)
    unique_candidates, duplicate_of = _deduplicate_candidates(
        candidates,
        [] if args.reexecute_prior_duplicates else prior,
    )
    unique_keys = {
        (row["task_id"], row["sample_index"]) for row in unique_candidates
    }

    base_urls = [args.base_url, *args.additional_base_url]
    if len(base_urls) != len(set(base_urls)):
        parser.error("Executor base URLs must be unique")

    static_results: list[dict[str, Any]] = []
    jobs: list[dict[str, Any]] = []
    for candidate in candidates:
        result = prepare_execution_result(
            candidate,
            executor_model=args.model,
            condition=args.condition_label,
        )
        pipeline_key = (
            str(candidate["task_id"]),
            tuple(map(str, candidate.get("pipeline", ()))),
        )
        result["prior_pipeline_seen"] = pipeline_key in prior_keys
        result["prior_duplicate_policy"] = (
            "fresh-reexecute"
            if args.reexecute_prior_duplicates
            else "skip-execution"
        )
        result["execution_isolation"] = (
            "process" if args.workers > 1 else "sequential"
        )
        candidate_key = (candidate["task_id"], candidate["sample_index"])
        if candidate_key in duplicate_of:
            result["execution_status"] = "duplicate"
            result["duplicate_of_sample_index"] = duplicate_of[candidate_key]
            static_results.append(result)
        elif candidate_key not in unique_keys or candidate["status"] != "ok":
            result["execution_status"] = "skipped"
            static_results.append(result)
        else:
            jobs.append(
                {
                    "candidate": candidate,
                    "result": result,
                    "model": args.model,
                    "base_url": base_urls[len(jobs) % len(base_urls)],
                    "output_directory": str(args.output.parent / "candidate"),
                    "scenario_timeout_seconds": args.scenario_timeout_seconds,
                }
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    existing_results = (
        _read_jsonl(args.output)
        if args.resume and args.output.is_file()
        else []
    )
    completed_keys = {
        (str(row["task_id"]), int(row.get("sample_index", 0)))
        for row in existing_results
    }
    static_results = [
        row
        for row in static_results
        if (str(row["task_id"]), int(row.get("sample_index", 0)))
        not in completed_keys
    ]
    jobs = [
        job
        for job in jobs
        if (
            str(job["candidate"]["task_id"]),
            int(job["candidate"].get("sample_index", 0)),
        )
        not in completed_keys
    ]
    execution_started = time.perf_counter()
    completed_results = [*existing_results, *static_results]
    output_mode = "a" if args.resume and args.output.exists() else "w"
    with args.output.open(output_mode, encoding="utf-8") as handle:
        for result in static_results:
            handle.write(json.dumps(result, ensure_ascii=True) + "\n")
            handle.flush()
        if args.workers == 1:
            for job in jobs:
                result = _execute_candidate_job(job)
                handle.write(json.dumps(result, ensure_ascii=True) + "\n")
                handle.flush()
                completed_results.append(result)
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                futures = [pool.submit(_execute_candidate_job, job) for job in jobs]
                for future in as_completed(futures):
                    result = future.result()
                    handle.write(json.dumps(result, ensure_ascii=True) + "\n")
                    handle.flush()
                    completed_results.append(result)
    execution_wall_seconds = time.perf_counter() - execution_started
    if args.timing_output is not None:
        timing = {
            "protocol": "candidate reward collection from a preloaded executor",
            "model_load_included": False,
            "wall_seconds": execution_wall_seconds,
            "executed_job_seconds_sum": sum(
                float(row.get("execution_seconds", 0.0) or 0.0)
                for row in completed_results
            ),
            "candidate_count": len(candidates),
            "executed_candidate_count": sum(
                row.get("execution_status") == "ok" for row in completed_results
            ),
            "duplicate_candidate_count": sum(
                row.get("execution_status") == "duplicate"
                for row in completed_results
            ),
            "error_candidate_count": sum(
                row.get("execution_status") == "error" for row in completed_results
            ),
            "workers": args.workers,
            "executor_endpoints": base_urls,
            "resumed_candidate_count": len(existing_results),
        }
        args.timing_output.parent.mkdir(parents=True, exist_ok=True)
        args.timing_output.write_text(
            json.dumps(timing, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )


def _execute_candidate_job(job: dict[str, Any]) -> dict[str, Any]:
    candidate = dict(job["candidate"])
    result = dict(job["result"])
    run_name = f'{candidate["task_id"]}__sample_{candidate["sample_index"]:02d}'
    started = time.perf_counter()
    try:
        with _scenario_timeout(int(job["scenario_timeout_seconds"])):
            evaluation = run_toolsandbox_scenario(
                task_id=candidate["task_id"],
                model_name=str(job["model"]),
                base_url=str(job["base_url"]),
                output_directory=Path(str(job["output_directory"])),
                guidance=render_candidate_guidance(candidate["pipeline"]),
                user_mode="auto",
                scenario_name=run_name,
            )
        result.update(evaluation)
        result.update(planned_execution_metrics(candidate["pipeline"], evaluation))
        result["execution_status"] = "ok"
    except _ScenarioTimeoutInterrupt as error:
        result.update(
            {
                "execution_status": "error",
                "execution_error": f"ScenarioTimeout: {error}",
            }
        )
    except Exception as error:
        result.update(
            {
                "execution_status": "error",
                "execution_error": f"{type(error).__name__}: {error}",
            }
        )
    result["execution_seconds"] = time.perf_counter() - started
    return result


@contextmanager
def _scenario_timeout(seconds: int):
    if not hasattr(signal, "SIGALRM"):
        yield
        return

    def _raise_timeout(_signum: int, _frame: Any) -> None:
        raise _ScenarioTimeoutInterrupt(
            f"ToolSandbox scenario exceeded {seconds}s"
        )

    previous_handler = signal.signal(signal.SIGALRM, _raise_timeout)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous_handler)


def _deduplicate_candidates(
    candidates: list[dict[str, Any]],
    prior_candidates: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], dict[tuple[str, int], int]]:
    unique: list[dict[str, Any]] = []
    first_sample: dict[tuple[str, tuple[str, ...]], int] = {}
    duplicate_of: dict[tuple[str, int], int] = {}
    for candidate in prior_candidates or []:
        if candidate.get("execution_status", "ok") != "ok":
            continue
        pipeline = tuple(map(str, candidate.get("pipeline", ())))
        if not pipeline:
            continue
        first_sample.setdefault(
            (str(candidate["task_id"]), pipeline),
            int(candidate.get("sample_index", -1)),
        )
    for candidate in candidates:
        if candidate.get("status") != "ok":
            continue
        pipeline_key = (candidate["task_id"], tuple(candidate["pipeline"]))
        candidate_key = (candidate["task_id"], candidate["sample_index"])
        if pipeline_key in first_sample:
            duplicate_of[candidate_key] = first_sample[pipeline_key]
            continue
        first_sample[pipeline_key] = candidate["sample_index"]
        unique.append(candidate)
    return unique, duplicate_of


def _prior_pipeline_keys(
    rows: list[dict[str, Any]],
) -> set[tuple[str, tuple[str, ...]]]:
    return {
        (str(row["task_id"]), tuple(map(str, row["pipeline"])))
        for row in rows
        if row.get("execution_status", "ok") == "ok" and row.get("pipeline")
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


_SOURCE_EXECUTION_FIELDS = {
    "model",
    "similarity",
    "milestone_similarity",
    "minefield_similarity",
    "verified_success",
    "verified_action_success",
    "action_milestone_scores",
    "raw_pipeline",
    "successful_pipeline",
    "tool_calls",
    "failed_tool_calls",
    "removed_failed_calls",
    "collapsed_repetitions",
    "conversation_path",
    "turn_count",
    "milestone_mapping",
    "minefield_mapping",
    "execution_status",
    "execution_error",
}


def prepare_execution_result(
    candidate: dict[str, Any], *, executor_model: str, condition: str
) -> dict[str, Any]:
    result = {
        key: value
        for key, value in candidate.items()
        if key not in _SOURCE_EXECUTION_FIELDS
    }
    if candidate.get("model") is not None:
        result["source_model"] = candidate["model"]
    result.update({"model": executor_model, "condition": condition})
    return result


def planned_execution_metrics(
    planned_pipeline: list[str], evaluation: dict[str, Any]
) -> dict[str, Any]:
    attempted = set(map(str, evaluation.get("executed_raw_pipeline", ())))
    successful = set(
        map(str, evaluation.get("executed_successful_pipeline", ()))
    )
    planned = list(map(str, planned_pipeline))
    return {
        "planned_action_attempted_fraction": (
            sum(action in attempted for action in planned) / len(planned)
            if planned
            else 0.0
        ),
        "planned_action_succeeded_fraction": (
            sum(action in successful for action in planned) / len(planned)
            if planned
            else 0.0
        ),
        "planned_terminal_action_attempted": bool(planned)
        and planned[-1] in attempted,
        "planned_terminal_action_succeeded": bool(planned)
        and planned[-1] in successful,
    }


if __name__ == "__main__":
    main()
