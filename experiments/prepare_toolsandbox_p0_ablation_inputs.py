#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluations", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    rows = [
        row
        for path in args.evaluations
        for row in read_jsonl(path)
        if row.get("status") == "ok" and row.get("pipeline")
    ]
    if not rows:
        raise ValueError("No successful candidate records were found")
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[normalize_task_id(str(row["task_id"]))].append(row)
    for task_rows in grouped.values():
        task_rows.sort(
            key=lambda row: (
                int(row.get("round_index", 0)),
                int(row.get("sample_index", 0)),
                canonical_pipeline(row),
            )
        )

    arms = {
        "single-hard-teacher": [
            with_reward(task_rows[0], 1.0) for task_rows in grouped.values()
        ],
        "all-unfiltered": [with_reward(row, 1.0) for row in rows],
        "positive-hard": [
            with_reward(best_positive(task_rows), 1.0)
            if has_positive(task_rows)
            else with_reward(task_rows[0], 0.0)
            for task_rows in grouped.values()
        ],
        "positive-soft": [
            with_reward(row, 1.0)
            for task_rows in grouped.values()
            for row in positive_rows_or_zero_sentinel(task_rows)
        ],
        "reward-weighted": rows,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "protocol": "toolsandbox-p0-fixed-outcome-ablation-v1",
        "source_inputs": [source_record(path) for path in args.evaluations],
        "source_records": len(rows),
        "task_count": len(grouped),
        "arms": {},
    }
    for name, arm_rows in arms.items():
        path = args.output_dir / f"{name}.jsonl"
        write_jsonl(path, arm_rows)
        manifest["arms"][name] = {
            "path": str(path.resolve()),
            "records": len(arm_rows),
            "tasks": len(
                {normalize_task_id(str(row["task_id"])) for row in arm_rows}
            ),
            "sha256": sha256_file(path),
        }

    teacher_metrics = {
        "protocol": "teacher-first-candidate-direct-injection",
        "generated_pipelines": {
            task_id: list(task_rows[0]["pipeline"])
            for task_id, task_rows in sorted(grouped.items())
        },
    }
    teacher_path = args.output_dir / "teacher-direct-metrics.json"
    teacher_path.write_text(
        json.dumps(teacher_metrics, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    manifest["teacher_direct"] = {
        "path": str(teacher_path.resolve()),
        "tasks": len(teacher_metrics["generated_pipelines"]),
        "sha256": sha256_file(teacher_path),
    }
    accepted_metrics = {
        "protocol": "best-positive-teacher-direct-injection-with-no-plan-fallback",
        "training_task_ids": sorted(grouped),
        "heldout_task_ids": [],
        "generated_pipelines": {
            task_id: (
                list(best_positive(task_rows)["pipeline"])
                if has_positive(task_rows)
                else []
            )
            for task_id, task_rows in sorted(grouped.items())
        },
    }
    accepted_path = args.output_dir / "accepted-direct-metrics.json"
    accepted_path.write_text(
        json.dumps(accepted_metrics, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    manifest["accepted_direct"] = {
        "path": str(accepted_path.resolve()),
        "tasks": len(accepted_metrics["generated_pipelines"]),
        "tasks_with_positive_support": sum(
            has_positive(task_rows) for task_rows in grouped.values()
        ),
        "sha256": sha256_file(accepted_path),
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, sort_keys=True))


def normalize_task_id(task_id: str) -> str:
    for suffix in ("__sample_00", "__sample_0"):
        if task_id.endswith(suffix):
            return task_id[: -len(suffix)]
    return task_id


def canonical_pipeline(row: dict[str, Any]) -> tuple[str, ...]:
    return tuple(str(action) for action in row.get("pipeline", ()))


def has_positive(rows: Iterable[dict[str, Any]]) -> bool:
    return any(float(row.get("similarity", 0.0)) > 0.0 for row in rows)


def best_positive(rows: list[dict[str, Any]]) -> dict[str, Any]:
    positive = [row for row in rows if float(row.get("similarity", 0.0)) > 0.0]
    if not positive:
        raise ValueError("Task has no positive candidate")
    return max(
        positive,
        key=lambda row: (
            float(row.get("similarity", 0.0)),
            -int(row.get("round_index", 0)),
            tuple(reversed(canonical_pipeline(row))),
        ),
    )


def positive_rows_or_zero_sentinel(
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    positive = [row for row in rows if float(row.get("similarity", 0.0)) > 0.0]
    return positive or [rows[0]]


def with_reward(row: dict[str, Any], reward: float) -> dict[str, Any]:
    copied = dict(row)
    copied["similarity"] = reward
    copied["ablation_original_similarity"] = float(row.get("similarity", 0.0))
    return copied


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def source_record(path: Path) -> dict[str, Any]:
    return {
        "path": str(path.resolve()),
        "records": len(read_jsonl(path)),
        "sha256": sha256_file(path),
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    main()
