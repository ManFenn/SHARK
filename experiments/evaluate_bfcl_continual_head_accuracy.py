#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from evaluate_bfcl_continual import file_sha256, rows_for_bucket, split_arrays
from evaluate_bfcl_continual_free_running import (
    build_head_snapshots,
    history_metric,
    normalized_auc_over_axis,
    validate_inputs,
    validate_rephased_manifest,
    validate_selection,
)


MODELS = ("acil_rls_no_replay", "bp_linear_no_replay", "bp_mlp_no_replay")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate continual action heads on cached canonical BFCL prefixes"
    )
    parser.add_argument("--feature-cache", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--phase-manifest", type=Path)
    parser.add_argument("--selection-from", type=Path, required=True)
    parser.add_argument("--stage", choices=("validation", "heldout"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--linear-learning-rate", type=float, default=1e-3)
    parser.add_argument("--linear-epochs", type=int, default=200)
    parser.add_argument("--linear-weight-decay", type=float, default=1e-4)
    parser.add_argument(
        "--bp-objective",
        choices=("cross_entropy", "squared_error"),
        default="cross_entropy",
    )
    parser.add_argument("--mlp-hidden-size", type=int, default=256)
    parser.add_argument("--mlp-seed", type=int, default=0)
    parser.add_argument("--mlp-learning-rate", type=float, default=1e-3)
    parser.add_argument("--mlp-epochs", type=int, default=200)
    parser.add_argument("--mlp-weight-decay", type=float, default=1e-4)
    parser.add_argument("--evaluate-model", action="append")
    args = parser.parse_args()

    base = json.loads(args.manifest.read_text(encoding="utf-8"))
    schedule = (
        json.loads(args.phase_manifest.read_text(encoding="utf-8"))
        if args.phase_manifest is not None
        else base
    )
    if args.phase_manifest is not None:
        validate_rephased_manifest(base, schedule)
    cache = np.load(args.feature_cache)
    cache_sha256 = file_sha256(args.feature_cache)
    validate_inputs(cache, base, args.stage)
    selection = json.loads(args.selection_from.read_text(encoding="utf-8"))
    validate_selection(selection, cache, base, cache_sha256)
    selected_models = tuple(args.evaluate_model or MODELS)
    unknown = set(selected_models) - set(MODELS)
    if unknown:
        parser.error(f"Unknown model(s): {sorted(unknown)}")

    startup_phase_count = int(schedule.get("startup_phase_count", 1))
    training_cost: dict[str, Any] = {}
    snapshots = build_head_snapshots(
        cache,
        schedule,
        ridge=float(selection["selected"]["ridge"]),
        forgetting_factor=float(selection["selected"]["forgetting_factor"]),
        replay_capacity=128,
        seed=args.seed,
        linear_learning_rate=args.linear_learning_rate,
        linear_epochs=args.linear_epochs,
        linear_weight_decay=args.linear_weight_decay,
        bp_objective=args.bp_objective,
        mlp_hidden_size=args.mlp_hidden_size,
        mlp_learning_rate=args.mlp_learning_rate,
        mlp_epochs=args.mlp_epochs,
        mlp_weight_decay=args.mlp_weight_decay,
        mlp_seed=args.mlp_seed,
        startup_phase_count=startup_phase_count,
        training_cost=training_cost,
    )
    evaluation_split = split_arrays(cache, args.stage)
    evaluation_split["actions"] = cache["actions"]
    result = evaluate_teacher_forced_heads(
        evaluation_split,
        schedule,
        snapshots,
        selected_models,
        stage=args.stage,
        startup_phase_count=startup_phase_count,
    )
    result.update(
        {
            "protocol": "teacher-forced canonical-prefix continual head evaluation",
            "stage": args.stage,
            "seed": args.seed,
            "feature_cache": str(args.feature_cache),
            "feature_cache_sha256": cache_sha256,
            "manifest": str(args.manifest),
            "manifest_sha256": base["manifest_sha256"],
            "phase_manifest": (
                str(args.phase_manifest) if args.phase_manifest is not None else None
            ),
            "phase_manifest_sha256": schedule["manifest_sha256"],
            "startup_phase_count": startup_phase_count,
            "training_cost": {name: training_cost[name] for name in selected_models},
            "head_hyperparameters": {
                "linear_learning_rate": args.linear_learning_rate,
                "linear_epochs": args.linear_epochs,
                "linear_weight_decay": args.linear_weight_decay,
                "bp_objective": args.bp_objective,
                "mlp_hidden_size": args.mlp_hidden_size,
                "mlp_seed": args.mlp_seed,
                "mlp_learning_rate": args.mlp_learning_rate,
                "mlp_epochs": args.mlp_epochs,
                "mlp_weight_decay": args.mlp_weight_decay,
            },
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({"output": str(args.output), "summary": result["summary"]}))


def evaluate_teacher_forced_heads(
    split: dict[str, np.ndarray],
    manifest: dict[str, Any],
    snapshots: Sequence[dict[str, Any]],
    model_names: Sequence[str],
    *,
    stage: str,
    startup_phase_count: int,
) -> dict[str, Any]:
    if len(snapshots) != len(manifest["phases"]):
        raise ValueError("Head snapshots must align with phases")
    phase_results = []
    cohort_history: dict[str, dict[int, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for phase, heads in zip(manifest["phases"], snapshots):
        phase_index = int(phase["phase"])
        models = {}
        for model_name in model_names:
            buckets = {
                bucket: teacher_forced_metrics(
                    split,
                    phase,
                    manifest,
                    heads[model_name],
                    stage=stage,
                    bucket=bucket,
                )
                for bucket in ("all_seen", "new", "old")
            }
            models[model_name] = buckets
            for cohort in range(phase_index + 1):
                metric = teacher_forced_metrics_for_sample_ids(
                    split,
                    manifest,
                    phase_index,
                    heads[model_name],
                    manifest["phases"][cohort]["splits"][stage]["new"][
                        "sample_ids"
                    ],
                )
                if metric["samples"]:
                    cohort_history[model_name][cohort].append(
                        metric["teacher_forced_pipeline_exact"]
                    )
        phase_results.append(
            {
                "phase": phase_index,
                "active_tools": len(phase["active_tools"]),
                "new_tools": len(phase["new_tools"]),
                "new_training_samples": len(
                    phase["splits"]["train"]["new"]["sample_ids"]
                ),
                "models": models,
            }
        )

    startup_end = startup_phase_count - 1
    startup_ids = [
        sample_id
        for phase in manifest["phases"][:startup_phase_count]
        for sample_id in phase["splits"][stage]["new"]["sample_ids"]
    ]
    positions = [
        len(phase["active_tools"]) for phase in manifest["phases"][startup_end:]
    ]
    summary = {}
    for model_name in model_names:
        all_seen = [
            phase["models"][model_name]["all_seen"] for phase in phase_results
        ]
        reported_pipeline = [
            float(item["teacher_forced_pipeline_exact"])
            for item in all_seen[startup_end:]
        ]
        reported_prefix = [
            float(item["prefix_accuracy"]) for item in all_seen[startup_end:]
        ]
        startup_curve = [
            teacher_forced_metrics_for_sample_ids(
                split,
                manifest,
                phase_index,
                snapshots[phase_index][model_name],
                startup_ids,
            )["teacher_forced_pipeline_exact"]
            for phase_index in range(startup_end, len(manifest["phases"]))
        ]
        summary[model_name] = {
            "reported_checkpoint_names": ["startup"]
            + [f"increment_{index}" for index in range(1, len(reported_pipeline))],
            "reported_pipeline_exact": reported_pipeline,
            "reported_prefix_accuracy": reported_prefix,
            "startup_cohort_pipeline_exact": startup_curve,
            "startup_to_final_drop": startup_curve[0] - startup_curve[-1],
            "startup_peak_forgetting": max(startup_curve) - startup_curve[-1],
            "final_pipeline_exact": reported_pipeline[-1],
            "final_prefix_accuracy": reported_prefix[-1],
            "tool_normalized_pipeline_auc": normalized_auc_over_axis(
                reported_pipeline, positions
            ),
            "average_forgetting": history_metric(
                cohort_history[model_name], "forgetting"
            ),
            "backward_transfer": history_metric(cohort_history[model_name], "bwt"),
        }
    return {"phases": phase_results, "summary": summary}


def teacher_forced_metrics(
    split: dict[str, np.ndarray],
    phase: dict[str, Any],
    manifest: dict[str, Any],
    head: Any,
    *,
    stage: str,
    bucket: str,
) -> dict[str, Any]:
    selected = rows_for_bucket(split, phase, stage, bucket)
    sample_ids = phase["splits"][stage][bucket]["sample_ids"]
    return teacher_forced_metrics_for_rows(
        split,
        manifest,
        int(phase["phase"]),
        head,
        selected,
        sample_ids,
    )


def teacher_forced_metrics_for_sample_ids(
    split: dict[str, np.ndarray],
    manifest: dict[str, Any],
    phase_index: int,
    head: Any,
    sample_ids: Sequence[str],
) -> dict[str, Any]:
    selected_ids = set(map(str, sample_ids))
    selected = np.asarray(
        [str(sample_id) in selected_ids for sample_id in split["sample_ids"]],
        dtype=bool,
    )
    return teacher_forced_metrics_for_rows(
        split, manifest, phase_index, head, selected, sample_ids
    )


def teacher_forced_metrics_for_rows(
    split: dict[str, np.ndarray],
    manifest: dict[str, Any],
    phase_index: int,
    head: Any,
    selected: np.ndarray,
    sample_ids: Sequence[str],
) -> dict[str, Any]:
    canonical = np.asarray(split["canonical_mask"], dtype=bool)
    selected = np.asarray(selected, dtype=bool) & canonical
    if not np.any(selected):
        return {"samples": 0, "prefixes": 0, "prefix_accuracy": 0.0,
                "teacher_forced_pipeline_exact": 0.0}
    scores = np.asarray(head.scores(split["features"][selected]), dtype=np.float64)
    actions = tuple(map(str, split["actions"])) if "actions" in split else ()
    if not actions:
        raise ValueError("Split arrays must include actions")
    globally_active = np.asarray(
        [
            action not in manifest["tool_introduction_phase"]
            or int(manifest["tool_introduction_phase"][action]) <= phase_index
            for action in actions
        ],
        dtype=bool,
    )
    allowed = np.asarray(split["masks"][selected], dtype=bool) & globally_active
    scores[~allowed] = -np.inf
    predictions = np.argmax(scores, axis=1)
    targets = np.argmax(split["canonical_targets"][selected], axis=1)
    correct = predictions == targets
    row_sample_ids = np.asarray(split["sample_ids"])[selected].astype(str)
    requested = set(map(str, sample_ids))
    per_sample = [
        bool(np.all(correct[row_sample_ids == sample_id]))
        for sample_id in sorted(requested)
        if np.any(row_sample_ids == sample_id)
    ]
    return {
        "samples": len(per_sample),
        "prefixes": int(len(correct)),
        "prefix_accuracy": float(np.mean(correct)),
        "teacher_forced_pipeline_exact": float(np.mean(per_sample)),
    }


if __name__ == "__main__":
    main()
