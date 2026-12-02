#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from cag.model.analytic_action_head import AnalyticActionHead
from cag.model.continual_baselines import ReservoirReplayBuffer


PROTOCOL_VERSION = 1
SELECTION_RULE = (
    "mean all-seen validation canonical teacher-forced pipeline exact, then "
    "mean next-action top1, final exact, final top1, and larger forgetting factor"
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature-cache", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--stage", choices=("validation", "heldout"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--selection-from", type=Path)
    parser.add_argument("--ridge", type=float, action="append")
    parser.add_argument("--forgetting-factor", type=float, action="append")
    parser.add_argument("--replay-capacity", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20260717)
    args = parser.parse_args()

    manifest_bytes = args.manifest.read_bytes()
    manifest = json.loads(manifest_bytes)
    cache = np.load(args.feature_cache)
    cache_sha256 = file_sha256(args.feature_cache)
    validate_inputs(cache, manifest, args.stage)
    selection_sha256 = None
    if args.stage == "heldout":
        if args.selection_from is None:
            parser.error("--selection-from is required for heldout evaluation")
        selection_bytes = args.selection_from.read_bytes()
        selection = json.loads(selection_bytes)
        validate_selection(selection, cache, manifest, cache_sha256)
        selected_ridge = float(selection["selected"]["ridge"])
        selected_factor = float(selection["selected"]["forgetting_factor"])
        candidates: list[dict[str, Any]] = []
        selection_sha256 = hashlib.sha256(selection_bytes).hexdigest()
    else:
        if args.selection_from is not None:
            parser.error("--selection-from is only valid for heldout evaluation")
        ridges = tuple(args.ridge or (0.001, 0.01, 0.1, 1.0))
        factors = tuple(args.forgetting_factor or (1.0, 0.9, 0.5))
        candidates = [
            score_candidate(cache, manifest, args.stage, ridge, factor)
            for ridge in ridges
            for factor in factors
        ]
        selected = max(candidates, key=candidate_key)
        selected_ridge = float(selected["ridge"])
        selected_factor = float(selected["forgetting_factor"])

    result = evaluate_selected(
        cache,
        manifest,
        args.stage,
        ridge=selected_ridge,
        forgetting_factor=selected_factor,
        replay_capacity=args.replay_capacity,
        seed=args.seed,
    )
    result.update(
        {
            "protocol_version": PROTOCOL_VERSION,
            "stage": args.stage,
            "feature_cache": str(args.feature_cache),
            "feature_cache_sha256": cache_sha256,
            "manifest": str(args.manifest),
            "manifest_file_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
            "manifest_sha256": manifest["manifest_sha256"],
            "selection_rule": SELECTION_RULE,
            "selected": {
                "ridge": selected_ridge,
                "forgetting_factor": selected_factor,
            },
            "selection_candidates": candidates,
            "selection_from": (
                str(args.selection_from) if args.selection_from is not None else None
            ),
            "selection_artifact_sha256": selection_sha256,
            "scope": (
                "adapted BFCL add-only tool stream; teacher-forced planner metrics, "
                "not official BFCL leaderboard or executor success"
            ),
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "stage": args.stage,
                "selected": result["selected"],
                "models": result["summary"],
                "output": str(args.output),
            },
            sort_keys=True,
        )
    )


def score_candidate(
    cache: Any,
    manifest: dict[str, Any],
    split: str,
    ridge: float,
    forgetting_factor: float,
) -> dict[str, Any]:
    if ridge <= 0.0 or not 0.0 < forgetting_factor <= 1.0:
        raise ValueError("Invalid ridge or forgetting factor")
    arrays = split_arrays(cache, split)
    train = split_arrays(cache, "train")
    head = AnalyticActionHead.empty(
        train["features"].shape[1], train["targets"].shape[1], ridge=ridge
    )
    phase_metrics = []
    for phase in manifest["phases"]:
        train_rows = rows_for_bucket(train, phase, "train", "new")
        head.update_batch(
            train["features"][train_rows],
            train["targets"][train_rows],
            forgetting_factor=(1.0 if phase["phase"] == 0 else forgetting_factor),
        )
        eval_rows = rows_for_bucket(arrays, phase, split, "all_seen")
        if not np.any(eval_rows):
            continue
        phase_metrics.append(
            evaluate_rows(
                head, arrays, eval_rows, active_indices(cache, phase, manifest)
            )
        )
    return {
        "ridge": ridge,
        "forgetting_factor": forgetting_factor,
        "mean_all_seen_teacher_forced_pipeline_exact": float(
            np.mean([row["canonical_teacher_forced_pipeline_exact"] for row in phase_metrics])
        ),
        "mean_all_seen_next_action_top1": float(
            np.mean([row["next_action_top1"] for row in phase_metrics])
        ),
        "final_teacher_forced_pipeline_exact": phase_metrics[-1][
            "canonical_teacher_forced_pipeline_exact"
        ],
        "final_next_action_top1": phase_metrics[-1]["next_action_top1"],
    }


def candidate_key(row: dict[str, Any]) -> tuple[float, ...]:
    return (
        row["mean_all_seen_teacher_forced_pipeline_exact"],
        row["mean_all_seen_next_action_top1"],
        row["final_teacher_forced_pipeline_exact"],
        row["final_next_action_top1"],
        row["forgetting_factor"],
        -row["ridge"],
    )


def evaluate_selected(
    cache: Any,
    manifest: dict[str, Any],
    split: str,
    *,
    ridge: float,
    forgetting_factor: float,
    replay_capacity: int,
    seed: int,
) -> dict[str, Any]:
    train = split_arrays(cache, "train")
    evaluation = split_arrays(cache, split)
    dimension = train["features"].shape[1]
    action_count = train["targets"].shape[1]
    cumulative = AnalyticActionHead.empty(dimension, action_count, ridge=ridge)
    exact_rls = AnalyticActionHead.empty(dimension, action_count, ridge=ridge)
    replay = ReservoirReplayBuffer(capacity=replay_capacity, seed=seed)
    oracle = AnalyticActionHead.fit(train["features"], train["targets"], ridge=ridge)
    frozen: AnalyticActionHead | None = None
    historical_rows = np.zeros(len(train["features"]), dtype=bool)
    histories: dict[str, dict[int, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    phase_results: list[dict[str, Any]] = []
    update_seconds: dict[str, float] = defaultdict(float)
    final_models: dict[str, Any] = {}

    for phase in manifest["phases"]:
        phase_index = int(phase["phase"])
        new_train = rows_for_bucket(train, phase, "train", "new")
        historical_rows |= new_train
        features = train["features"][new_train]
        targets = train["targets"][new_train]

        started = time.perf_counter()
        cumulative.update_batch(
            features,
            targets,
            forgetting_factor=(1.0 if phase_index == 0 else forgetting_factor),
        )
        update_seconds["acil_cumulative_rls"] += time.perf_counter() - started
        started = time.perf_counter()
        exact_rls.update_batch(features, targets)
        update_seconds["cumulative_rls_1"] += time.perf_counter() - started
        if phase_index == 0:
            frozen = AnalyticActionHead.fit(features, targets, ridge=ridge)
        current_only = timed_fit(
            features, targets, ridge, update_seconds, "current_only_ridge"
        )
        joint = timed_fit(
            train["features"][historical_rows],
            train["targets"][historical_rows],
            ridge,
            update_seconds,
            "joint_historical_ridge",
        )
        replay.add(features, targets)
        replay_features, replay_targets = replay.arrays()
        replay_head = timed_fit(
            replay_features,
            replay_targets,
            ridge,
            update_seconds,
            f"reservoir_replay_{replay_capacity}",
        )
        assert frozen is not None
        models = {
            "acil_cumulative_rls": cumulative,
            "cumulative_rls_1": exact_rls,
            "joint_historical_ridge": joint,
            f"reservoir_replay_{replay_capacity}": replay_head,
            "current_only_ridge": current_only,
            "frozen_p0": frozen,
            "offline_full_stream_oracle": oracle,
        }
        final_models = models
        active = active_indices(cache, phase, manifest)
        metrics: dict[str, Any] = {}
        for model_name, head in models.items():
            buckets = {
                bucket: evaluate_rows(
                    head,
                    evaluation,
                    rows_for_bucket(evaluation, phase, split, bucket),
                    active,
                )
                for bucket in ("all_seen", "new", "old", "composition")
            }
            metrics[model_name] = buckets
            for cohort in range(phase_index + 1):
                cohort_rows = rows_for_bucket(
                    evaluation, manifest["phases"][cohort], split, "new"
                )
                if np.any(cohort_rows):
                    cohort_metric = evaluate_rows(
                        head, evaluation, cohort_rows, active
                    )
                    histories[model_name][cohort].append(
                        cohort_metric["next_action_top1"]
                    )
        phase_results.append(
            {
                "phase": phase_index,
                "active_tools": len(phase["active_tools"]),
                "new_tools": len(phase["new_tools"]),
                "new_train_records": len(
                    phase["splits"]["train"]["new"]["sample_ids"]
                ),
                "new_train_prefix_examples": int(np.sum(new_train)),
                "models": metrics,
            }
        )

    equivalence = {
        "weights_max_abs_error": float(
            np.max(np.abs(exact_rls.weights - final_models["joint_historical_ridge"].weights))
        ),
        "precision_max_abs_error": float(
            np.max(
                np.abs(
                    exact_rls.precision
                    - final_models["joint_historical_ridge"].precision
                )
            )
        ),
    }
    summary = {}
    for model_name, model in final_models.items():
        all_seen = [phase["models"][model_name]["all_seen"] for phase in phase_results]
        nonempty = [row for row in all_seen if row["prefix_examples"]]
        summary[model_name] = {
            "mean_all_seen_next_action_top1": mean_metric(
                nonempty, "next_action_top1"
            ),
            "mean_all_seen_teacher_forced_pipeline_exact": mean_metric(
                nonempty, "canonical_teacher_forced_pipeline_exact"
            ),
            "final_next_action_top1": all_seen[-1]["next_action_top1"],
            "final_teacher_forced_pipeline_exact": all_seen[-1][
                "canonical_teacher_forced_pipeline_exact"
            ],
            "average_forgetting": average_history(histories[model_name], "forgetting"),
            "backward_transfer": average_history(histories[model_name], "bwt"),
            "update_seconds": update_seconds.get(model_name, 0.0),
            "state_bytes": head_state_bytes(model),
        }
    summary[f"reservoir_replay_{replay_capacity}"]["state_bytes"] += replay.state_bytes
    return {
        "phases": phase_results,
        "summary": summary,
        "exact_rls_joint_equivalence": equivalence,
        "train_history_bytes": int(
            train["features"].nbytes + train["targets"].nbytes
        ),
        "replay_capacity": replay_capacity,
        "seed": seed,
    }


def evaluate_rows(
    head: Any,
    arrays: dict[str, np.ndarray],
    selected: np.ndarray,
    active: np.ndarray,
) -> dict[str, Any]:
    count = int(np.sum(selected))
    if not count:
        return {
            "prefix_examples": 0,
            "samples": 0,
            "next_action_top1": 0.0,
            "next_action_top5": 0.0,
            "canonical_teacher_forced_pipeline_exact": 0.0,
        }
    scores = head.scores(arrays["features"][selected])
    allowed = arrays["masks"][selected] & active[None, :]
    if np.any(~np.any(allowed, axis=1)):
        raise ValueError("An evaluation row has no active action")
    scores = np.where(allowed, scores, -np.inf)
    ranking = np.argsort(-scores, axis=1, kind="stable")
    targets = arrays["targets"][selected] > 0
    correct = targets[np.arange(count), ranking[:, 0]]
    top5 = np.any(np.take_along_axis(targets, ranking[:, :5], axis=1), axis=1)

    canonical_mask = arrays["canonical_mask"][selected]
    canonical_targets = arrays["canonical_targets"][selected] > 0
    canonical_correct = canonical_targets[
        np.arange(count), ranking[:, 0]
    ][canonical_mask]
    canonical_ids = arrays["sample_ids"][selected][canonical_mask]
    exact_by_sample: dict[str, bool] = {}
    for sample_id, is_correct in zip(canonical_ids, canonical_correct, strict=True):
        exact_by_sample[str(sample_id)] = exact_by_sample.get(str(sample_id), True) and bool(
            is_correct
        )
    return {
        "prefix_examples": count,
        "samples": len(exact_by_sample),
        "next_action_top1": float(np.mean(correct)),
        "next_action_top5": float(np.mean(top5)),
        "canonical_teacher_forced_pipeline_exact": float(
            np.mean(list(exact_by_sample.values()))
        ),
    }


def split_arrays(cache: Any, split: str) -> dict[str, np.ndarray]:
    return {
        name: cache[f"{split}_{name}"]
        for name in (
            "features",
            "targets",
            "masks",
            "sample_ids",
            "canonical_mask",
            "canonical_targets",
        )
    }


def rows_for_bucket(
    arrays: dict[str, np.ndarray],
    phase: dict[str, Any],
    split: str,
    bucket: str,
) -> np.ndarray:
    sample_ids = phase["splits"][split][bucket]["sample_ids"]
    return np.isin(arrays["sample_ids"].astype(str), sample_ids)


def active_indices(
    cache: Any, phase: dict[str, Any], manifest: dict[str, Any]
) -> np.ndarray:
    actions = cache["actions"].astype(str)
    active_tools = set(map(str, phase["active_tools"]))
    all_tools = set(map(str, manifest["tool_introduction_phase"]))
    non_tool_actions = set(actions) - all_tools
    if len(non_tool_actions) != 1:
        raise ValueError("Expected exactly one non-tool END action")
    return np.asarray(
        [action in active_tools or action in non_tool_actions for action in actions],
        dtype=bool,
    )


def timed_fit(
    features: np.ndarray,
    targets: np.ndarray,
    ridge: float,
    times: dict[str, float],
    name: str,
) -> AnalyticActionHead:
    started = time.perf_counter()
    head = AnalyticActionHead.fit(features, targets, ridge=ridge)
    times[name] += time.perf_counter() - started
    return head


def mean_metric(rows: list[dict[str, Any]], key: str) -> float:
    return float(np.mean([row[key] for row in rows])) if rows else 0.0


def average_history(history: dict[int, list[float]], kind: str) -> float:
    values = [items for items in history.values() if items]
    if not values:
        return 0.0
    if kind == "forgetting":
        return float(np.mean([max(items) - items[-1] for items in values]))
    if kind == "bwt":
        return float(np.mean([items[-1] - items[0] for items in values]))
    raise ValueError(f"Unknown history metric: {kind}")


def head_state_bytes(head: Any) -> int:
    return int(head.weights.nbytes + getattr(head, "precision", np.empty(0)).nbytes)


def validate_inputs(cache: Any, manifest: dict[str, Any], split: str) -> None:
    if int(manifest["protocol_version"]) != 3:
        raise ValueError("Expected BFCL continual manifest protocol version 3")
    if str(cache["manifest_sha256"].item()) != manifest["manifest_sha256"]:
        raise ValueError("Feature cache and manifest do not match")
    required = {f"{split}_features", "train_features", "actions"}
    missing = required - set(cache.files)
    if missing:
        raise ValueError(f"Feature cache is missing {sorted(missing)}")


def validate_selection(
    selection: dict[str, Any],
    cache: Any,
    manifest: dict[str, Any],
    current_cache_sha256: str,
) -> None:
    if selection.get("stage") != "validation":
        raise ValueError("Heldout selection must come from validation")
    if selection.get("manifest_sha256") != manifest["manifest_sha256"]:
        raise ValueError("Selection manifest does not match")
    if selection.get("feature_cache_sha256") != current_cache_sha256:
        raise ValueError("Validation and heldout feature caches do not match")
    if "selected" not in selection:
        raise ValueError("Selection artifact has no selected configuration")
    if cache["actions"].shape[0] <= 1:
        raise ValueError("Invalid action registry")

def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    main()
