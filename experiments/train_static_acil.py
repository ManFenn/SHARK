#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

from cag.model.action_tokens import ActionTokenRegistry
from cag.model.analytic_action_head import AnalyticActionHead
from cag.model.prefix_targets import build_prefix_targets
from cag.model.qwen_action_features import FrozenQwenActionFeatures
from cag.data.toolsandbox_adapter import _task_family
from cag.data.identifiability import filter_identifiable_tasks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rollouts", type=Path, required=True)
    parser.add_argument("--guidance-data", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--device",
        help="Explicit Transformers device such as cuda:0; defaults to device_map=auto",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--ridge", type=float, default=1.0)
    parser.add_argument("--semantic-prior-scale", type=float, default=0.0)
    parser.add_argument(
        "--feature-prompt",
        choices=("raw", "routing"),
        default="raw",
        help="Context used before extracting each frozen action feature",
    )
    parser.add_argument(
        "--feature-layer",
        type=int,
        default=-1,
        help="Hidden-state layer used as the frozen action feature",
    )
    parser.add_argument("--max-actions", type=int, default=12)
    parser.add_argument("--beam-size", type=int, default=5)
    parser.add_argument(
        "--tool-contracts",
        type=Path,
        help="Optional function contracts used in a shared slotted task prefix",
    )
    parser.add_argument("--holdout-fraction", type=float, default=0.0)
    parser.add_argument("--validation-fraction", type=float, default=0.0)
    parser.add_argument(
        "--split-manifest",
        type=Path,
        help="JSON file with explicit train, validation, and heldout task ID lists",
    )
    parser.add_argument(
        "--validate-split-only",
        action="store_true",
        help="Validate the filtered rollout population against the split and exit",
    )
    parser.add_argument(
        "--skip-heldout-evaluation",
        action="store_true",
        help="Keep heldout tasks locked while evaluating validation candidates",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--success-field",
        choices=("verified_success", "verified_action_success"),
        default="verified_action_success",
    )
    parser.add_argument(
        "--condition",
        action="append",
        help="Only train from these rollout conditions (repeatable)",
    )
    parser.add_argument(
        "--identifiable-only",
        action="store_true",
        help="Exclude planner inputs with conflicting oracle skill targets",
    )
    args = parser.parse_args()

    rollout_rows = _read_jsonl(args.rollouts)
    guidance_rows = _read_jsonl(args.guidance_data)
    task_text = {
        row["task_id"] + "_all_tools": row["task_text"] for row in guidance_rows
    }
    task_family = {
        row["task_id"] + "_all_tools": _task_family(
            row.get("task_family", row["task_id"])
        )
        for row in guidance_rows
    }
    identifiability_population = [
        row for row in guidance_rows if "SINGLE_USER_TURN" in row["categories"]
    ]
    identifiable_task_ids = {
        row["task_id"] + "_all_tools"
        for row in filter_identifiable_tasks(identifiability_population)
    }
    registry = ActionTokenRegistry.from_skills(
        [skill for row in guidance_rows for skill in row["available_tools"]]
    )
    pipelines_by_task: dict[str, list[list[str]]] = defaultdict(list)
    for row in rollout_rows:
        if args.condition and row.get("condition") not in args.condition:
            continue
        if args.identifiable_only and row["task_id"] not in identifiable_task_ids:
            continue
        is_success = row.get(args.success_field, row["verified_success"])
        if is_success and row["pipeline"]:
            pipelines_by_task[row["task_id"]].append(row["pipeline"])
    if not pipelines_by_task:
        raise ValueError("No verified successful pipelines found")

    if args.split_manifest:
        train_tasks, validation_tasks, heldout_tasks = _load_split_manifest(
            args.split_manifest, set(pipelines_by_task)
        )
    else:
        train_tasks, validation_tasks, heldout_tasks = _split_task_ids_three_way(
            sorted(pipelines_by_task),
            task_family,
            args.holdout_fraction,
            args.validation_fraction,
            args.seed,
        )
    if args.validate_split_only:
        print(
            json.dumps(
                {
                    "train_tasks": len(train_tasks),
                    "validation_tasks": len(validation_tasks),
                    "heldout_tasks": len(heldout_tasks),
                },
                sort_keys=True,
            )
        )
        return

    train_examples = _build_examples(pipelines_by_task, train_tasks)
    validation_examples = _build_examples(pipelines_by_task, validation_tasks)
    heldout_examples = _build_examples(pipelines_by_task, heldout_tasks)

    tool_contracts = _load_tool_contracts(args.tool_contracts)
    extractor = FrozenQwenActionFeatures(
        args.model,
        registry,
        device=args.device,
        feature_prompt=args.feature_prompt,
        feature_layer=args.feature_layer,
        tool_contracts=tool_contracts,
    )
    train_features, train_targets, support = _featurize_examples(
        extractor,
        registry,
        task_text,
        train_examples,
    )

    scale = np.sqrt(support / support.mean())[:, None]
    prior_weights = (
        extractor.action_prior_weights(args.semantic_prior_scale)
        if args.semantic_prior_scale > 0
        else None
    )
    head = AnalyticActionHead.fit(
        train_features * scale,
        train_targets * scale,
        ridge=args.ridge,
        prior_weights=prior_weights,
    )
    generation_task_ids = (
        train_tasks + validation_tasks
        if args.skip_heldout_evaluation
        else list(pipelines_by_task)
    )
    generated = {
        task_id: extractor.generate(task_text[task_id], head, args.max_actions)
        for task_id in generation_task_ids
    }
    metrics = {
        "verified_tasks": len(pipelines_by_task),
        "train_tasks": len(train_tasks),
        "validation_tasks": len(validation_tasks),
        "heldout_tasks": len(heldout_tasks),
        "train_task_ids": train_tasks,
        "validation_task_ids": validation_tasks,
        "heldout_task_ids": heldout_tasks,
        "train_families": sorted({task_family[task_id] for task_id in train_tasks}),
        "validation_families": sorted(
            {task_family[task_id] for task_id in validation_tasks}
        ),
        "heldout_families": sorted(
            {task_family[task_id] for task_id in heldout_tasks}
        ),
        "train_prefix_examples": len(train_examples),
        "validation_prefix_examples": len(validation_examples),
        "heldout_prefix_examples": len(heldout_examples),
        "actions": len(registry.actions),
        "train_next_action_top1": _next_action_accuracy(
            head, train_features, train_targets
        ),
        "train_next_action_top3": _next_action_topk_accuracy(
            head.scores(train_features), train_targets, 3
        ),
        "train_pipeline_exact": _pipeline_exact(
            generated, pipelines_by_task, train_tasks
        ),
        "generated_pipelines": generated,
        "ridge": args.ridge,
        "semantic_prior_scale": args.semantic_prior_scale,
        "holdout_fraction": args.holdout_fraction,
        "validation_fraction": args.validation_fraction,
        "split_manifest": str(args.split_manifest) if args.split_manifest else None,
        "skip_heldout_evaluation": args.skip_heldout_evaluation,
        "seed": args.seed,
        "success_field": args.success_field,
        "conditions": args.condition,
        "device": args.device,
        "feature_prompt": args.feature_prompt,
        "feature_layer": args.feature_layer,
        "tool_contracts": str(args.tool_contracts) if args.tool_contracts else None,
        "shared_slotted_prefix": tool_contracts is not None,
        "identifiable_only": args.identifiable_only,
        "train_target_actions": [
            action
            for action, seen in zip(
                registry.actions,
                np.any(train_targets > 0, axis=0),
                strict=True,
            )
            if seen
        ],
    }
    validation_features = np.empty((0, train_features.shape[1]), dtype=np.float64)
    validation_targets = np.empty((0, train_targets.shape[1]), dtype=np.float64)
    validation_support = np.empty(0, dtype=np.float64)
    if validation_examples:
        validation_features, validation_targets, validation_support = _featurize_examples(
            extractor,
            registry,
            task_text,
            validation_examples,
        )
        validation_scores = head.scores(validation_features)
        metrics.update(
            {
                "validation_next_action_top1": _next_action_topk_accuracy(
                    validation_scores, validation_targets, 1
                ),
                "validation_next_action_top5": _next_action_topk_accuracy(
                    validation_scores, validation_targets, 5
                ),
                "validation_target_mean_rank": _target_mean_rank(
                    validation_scores, validation_targets
                ),
                "validation_pipeline_exact": _pipeline_exact(
                    generated, pipelines_by_task, validation_tasks
                ),
            }
        )
    heldout_features = np.empty((0, train_features.shape[1]), dtype=np.float64)
    heldout_targets = np.empty((0, train_targets.shape[1]), dtype=np.float64)
    if heldout_examples and not args.skip_heldout_evaluation:
        heldout_features, heldout_targets, _ = _featurize_examples(
            extractor,
            registry,
            task_text,
            heldout_examples,
        )
        heldout_scores = head.scores(heldout_features)
        semantic_prior = extractor.action_prior_weights(1.0)
        prior_scores = heldout_features @ semantic_prior
        train_action_mask = np.any(train_targets > 0, axis=0)
        fully_covered_examples = np.all(
            np.logical_or(heldout_targets <= 0, train_action_mask[None, :]),
            axis=1,
        )
        covered_tasks, unseen_action_tasks = _partition_tasks_by_action_coverage(
            heldout_tasks,
            pipelines_by_task,
            set(np.asarray(registry.actions)[train_action_mask]),
        )
        beam_generated = {
            task_id: extractor.beam_generate(
                task_text[task_id],
                head,
                beam_size=args.beam_size,
                max_actions=args.max_actions,
            )
            for task_id in heldout_tasks
        }
        metrics.update(
            {
                "heldout_next_action_top1": _next_action_accuracy(
                    head, heldout_features, heldout_targets
                ),
                "heldout_next_action_top3": _next_action_topk_accuracy(
                    heldout_scores, heldout_targets, 3
                ),
                "heldout_next_action_top5": _next_action_topk_accuracy(
                    heldout_scores, heldout_targets, 5
                ),
                "heldout_target_mean_rank": _target_mean_rank(
                    heldout_scores, heldout_targets
                ),
                "semantic_prior_heldout_top1": _next_action_topk_accuracy(
                    prior_scores, heldout_targets, 1
                ),
                "semantic_prior_heldout_top5": _next_action_topk_accuracy(
                    prior_scores, heldout_targets, 5
                ),
                "semantic_prior_heldout_mean_rank": _target_mean_rank(
                    prior_scores, heldout_targets
                ),
                **_subset_rank_metrics(
                    "heldout_covered",
                    heldout_scores,
                    heldout_targets,
                    fully_covered_examples,
                ),
                **_subset_rank_metrics(
                    "heldout_unseen_action",
                    heldout_scores,
                    heldout_targets,
                    ~fully_covered_examples,
                ),
                "heldout_pipeline_exact": _pipeline_exact(
                    generated, pipelines_by_task, heldout_tasks
                ),
                "heldout_pipeline_recall_at_beam": _pipeline_recall(
                    beam_generated, pipelines_by_task, heldout_tasks
                ),
                "beam_size": args.beam_size,
                "beam_generated_pipelines": beam_generated,
                "heldout_covered_task_ids": covered_tasks,
                "heldout_unseen_action_task_ids": unseen_action_tasks,
                "heldout_covered_pipeline_exact": _pipeline_exact(
                    generated, pipelines_by_task, covered_tasks
                ),
                "heldout_unseen_action_pipeline_exact": _pipeline_exact(
                    generated, pipelines_by_task, unseen_action_tasks
                ),
            }
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    head.save(str(args.output_dir / "action_head.npz"))
    registry.save(args.output_dir / "action_registry.json")
    np.savez_compressed(
        args.output_dir / "feature_cache.npz",
        train_features=train_features,
        train_targets=train_targets,
        train_support=support,
        validation_features=validation_features,
        validation_targets=validation_targets,
        validation_support=validation_support,
        heldout_features=heldout_features,
        heldout_targets=heldout_targets,
        train_task_ids=np.asarray([example[0] for example in train_examples]),
        validation_task_ids=np.asarray(
            [example[0] for example in validation_examples]
        ),
        heldout_task_ids=np.asarray([example[0] for example in heldout_examples]),
        actions=np.asarray(registry.actions),
    )
    (args.output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metrics, sort_keys=True))


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _load_tool_contracts(path: Path | None) -> list[dict[str, object]] | None:
    if path is None:
        return None
    contracts = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(contracts, dict):
        raise ValueError("Tool contracts must be a name-to-contract mapping")
    return [
        {"type": "function", "function": contract}
        for _, contract in sorted(contracts.items())
    ]


def _load_split_manifest(
    path: Path, available_task_ids: set[str]
) -> tuple[list[str], list[str], list[str]]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    required = ("train_task_ids", "validation_task_ids", "heldout_task_ids")
    missing_keys = [key for key in required if key not in manifest]
    if missing_keys:
        raise ValueError(f"Split manifest missing keys: {missing_keys}")

    splits = tuple([str(task_id) for task_id in manifest[key]] for key in required)
    flattened = [task_id for split in splits for task_id in split]
    duplicates = sorted(
        {task_id for task_id in flattened if flattened.count(task_id) > 1}
    )
    if duplicates:
        raise ValueError(f"Split manifest has overlapping task IDs: {duplicates}")
    unknown = sorted(set(flattened) - available_task_ids)
    omitted = sorted(available_task_ids - set(flattened))
    if unknown:
        raise ValueError(f"Split manifest has unavailable task IDs: {unknown}")
    if omitted:
        raise ValueError(f"Split manifest omits available task IDs: {omitted}")
    if not splits[0] or not splits[2]:
        raise ValueError("Split manifest requires non-empty train and heldout splits")
    return splits


def _split_task_ids(
    task_ids: list[str],
    task_family: dict[str, str],
    holdout_fraction: float,
    seed: int,
) -> tuple[list[str], list[str]]:
    if not 0.0 <= holdout_fraction < 1.0:
        raise ValueError("holdout_fraction must be in [0, 1)")
    if holdout_fraction == 0.0 or len(task_ids) < 2:
        return task_ids, []
    families = sorted({task_family[task_id] for task_id in task_ids})
    rng = random.Random(seed)
    rng.shuffle(families)
    holdout_count = min(
        max(1, round(len(families) * holdout_fraction)),
        len(families) - 1,
    )
    heldout_families = set(families[:holdout_count])
    train = [task_id for task_id in task_ids if task_family[task_id] not in heldout_families]
    heldout = [
        task_id for task_id in task_ids if task_family[task_id] in heldout_families
    ]
    return train, heldout


def _split_task_ids_three_way(
    task_ids: list[str],
    task_family: dict[str, str],
    holdout_fraction: float,
    validation_fraction: float,
    seed: int,
) -> tuple[list[str], list[str], list[str]]:
    if validation_fraction < 0.0:
        raise ValueError("validation_fraction must be non-negative")
    if holdout_fraction + validation_fraction >= 1.0:
        raise ValueError("holdout and validation fractions must sum to less than 1")
    remaining, heldout = _split_task_ids(
        task_ids, task_family, holdout_fraction, seed
    )
    if validation_fraction == 0.0:
        return remaining, [], heldout
    relative_validation_fraction = validation_fraction / (1.0 - holdout_fraction)
    train, validation = _split_task_ids(
        remaining,
        task_family,
        relative_validation_fraction,
        seed + 1,
    )
    return train, validation, heldout


def _build_examples(
    pipelines_by_task: dict[str, list[list[str]]],
    task_ids: list[str],
) -> list[tuple[str, tuple[str, ...], dict[str, float], float]]:
    examples: list[tuple[str, tuple[str, ...], dict[str, float], float]] = []
    for task_id in task_ids:
        for target in build_prefix_targets(pipelines_by_task[task_id]):
            examples.append(
                (
                    task_id,
                    target.prefix,
                    target.next_action_probabilities,
                    target.support_weight,
                )
            )
    return examples


def _featurize_examples(
    extractor: FrozenQwenActionFeatures,
    registry: ActionTokenRegistry,
    task_text: dict[str, str],
    examples: list[tuple[str, tuple[str, ...], dict[str, float], float]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    features = np.stack(
        [extractor.extract(task_text[task_id], prefix) for task_id, prefix, _, _ in examples]
    )
    targets = np.zeros((len(examples), len(registry.actions)), dtype=np.float64)
    support = np.empty(len(examples), dtype=np.float64)
    for index, (_, _, probabilities, weight) in enumerate(examples):
        for action, probability in probabilities.items():
            targets[index, registry.action_index(action)] = probability
        support[index] = weight
    return features, targets, support


def _next_action_accuracy(
    head: AnalyticActionHead,
    features: np.ndarray,
    targets: np.ndarray,
) -> float:
    predicted = head.predict(features)
    return float(np.mean(targets[np.arange(len(targets)), predicted] > 0))


def _next_action_topk_accuracy(
    scores: np.ndarray,
    targets: np.ndarray,
    k: int,
) -> float:
    ranks = _target_ranks(scores, targets)
    return float(np.mean(ranks <= min(k, scores.shape[1])))


def _target_mean_rank(scores: np.ndarray, targets: np.ndarray) -> float:
    return float(np.mean(_target_ranks(scores, targets)))


def _target_ranks(scores: np.ndarray, targets: np.ndarray) -> np.ndarray:
    ranked_indices = np.argsort(-scores, axis=1, kind="stable")
    inverse_ranks = np.argsort(ranked_indices, axis=1, kind="stable")
    supported_ranks = np.where(targets > 0, inverse_ranks, scores.shape[1])
    return np.min(supported_ranks, axis=1) + 1


def _subset_rank_metrics(
    prefix: str,
    scores: np.ndarray,
    targets: np.ndarray,
    mask: np.ndarray,
) -> dict[str, float | int]:
    count = int(np.sum(mask))
    metrics: dict[str, float | int] = {f"{prefix}_examples": count}
    if count == 0:
        return metrics
    subset_scores = scores[mask]
    subset_targets = targets[mask]
    metrics.update(
        {
            f"{prefix}_next_action_top1": _next_action_topk_accuracy(
                subset_scores, subset_targets, 1
            ),
            f"{prefix}_next_action_top5": _next_action_topk_accuracy(
                subset_scores, subset_targets, 5
            ),
            f"{prefix}_target_mean_rank": _target_mean_rank(
                subset_scores, subset_targets
            ),
        }
    )
    return metrics


def _partition_tasks_by_action_coverage(
    task_ids: list[str],
    pipelines_by_task: dict[str, list[list[str]]],
    train_actions: set[str],
) -> tuple[list[str], list[str]]:
    covered: list[str] = []
    unseen: list[str] = []
    for task_id in task_ids:
        has_covered_pipeline = any(
            set(pipeline).issubset(train_actions)
            for pipeline in pipelines_by_task[task_id]
        )
        (covered if has_covered_pipeline else unseen).append(task_id)
    return covered, unseen


def _pipeline_exact(
    generated: dict[str, list[str]],
    pipelines_by_task: dict[str, list[list[str]]],
    task_ids: list[str],
) -> float:
    if not task_ids:
        return 0.0
    return sum(
        generated[task_id] in pipelines_by_task[task_id] for task_id in task_ids
    ) / len(task_ids)


def _pipeline_recall(
    generated: dict[str, list[list[str]]],
    pipelines_by_task: dict[str, list[list[str]]],
    task_ids: list[str],
) -> float:
    if not task_ids:
        return 0.0
    return sum(
        any(
            candidate in pipelines_by_task[task_id]
            for candidate in generated[task_id]
        )
        for task_id in task_ids
    ) / len(task_ids)


if __name__ == "__main__":
    main()
