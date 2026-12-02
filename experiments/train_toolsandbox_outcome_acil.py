#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np

from cag.model.action_tokens import ActionTokenRegistry
from cag.model.analytic_action_head import AnalyticActionHead
from cag.model.linear_action_head import LinearActionHead
from cag.model.mlp_action_head import MLPActionHead
from cag.model.prefix_targets import build_prefix_targets
from cag.model.qwen_action_features import FrozenQwenActionFeatures


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--evaluations", type=Path, action="append", required=True
    )
    parser.add_argument("--guidance-data", type=Path, required=True)
    parser.add_argument(
        "--task-id-mode",
        choices=("toolsandbox-all-tools", "exact"),
        default="toolsandbox-all-tools",
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--parent-dir", type=Path)
    parser.add_argument("--parent-update-scale", type=float, default=1.0)
    parser.add_argument("--reward-field", default="similarity")
    parser.add_argument("--minimum-reward", type=float, default=1e-8)
    parser.add_argument(
        "--pipeline-weighting",
        choices=("uniform-all", "positive-uniform", "raw", "reward-posterior"),
        default="raw",
    )
    parser.add_argument("--reward-temperature", type=float, default=0.2)
    parser.add_argument("--reward-power", type=float, default=1.0)
    parser.add_argument("--failed-tool-call-penalty", type=float, default=0.0)
    parser.add_argument("--terminal-success-bonus", type=float, default=0.0)
    parser.add_argument("--full-success-bonus", type=float, default=0.0)
    parser.add_argument("--teacher-scores", type=Path)
    parser.add_argument("--teacher-prior-scale", type=float, default=0.0)
    parser.add_argument("--ridge", type=float, default=1.0)
    parser.add_argument(
        "--analytic-solver", choices=("numpy", "torch"), default="numpy"
    )
    parser.add_argument(
        "--analytic-dtype", choices=("float32", "float64"), default="float64"
    )
    parser.add_argument("--semantic-prior-scale", type=float, default=0.1)
    parser.add_argument(
        "--head-type",
        choices=("analytic", "bp-linear", "bp-mlp"),
        default="analytic",
    )
    parser.add_argument("--mlp-hidden-size", type=int, default=256)
    parser.add_argument("--mlp-epochs", type=int, default=500)
    parser.add_argument("--mlp-learning-rate", type=float, default=1e-3)
    parser.add_argument("--mlp-weight-decay", type=float, default=1e-4)
    parser.add_argument("--mlp-seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--generation-batch-size",
        type=int,
        help=(
            "Batch size used for post-fit pipeline generation. Set to 1 for "
            "per-task deployment latency measurements."
        ),
    )
    parser.add_argument("--max-actions", type=int, default=8)
    parser.add_argument(
        "--feature-prompt", choices=("raw", "routing"), default="raw"
    )
    parser.add_argument("--feature-layer", type=int, default=-1)
    parser.add_argument(
        "--feature-pooling",
        choices=("last", "task_mean_last"),
        default="last",
    )
    parser.add_argument(
        "--heldout-task-id",
        action="append",
        default=[],
        help="Task ID excluded from head fitting but retained for generation",
    )
    args = parser.parse_args()
    if (
        args.minimum_reward < 0.0
        or args.ridge <= 0.0
        or args.reward_temperature <= 0.0
        or args.reward_power <= 0.0
        or args.failed_tool_call_penalty < 0.0
        or args.terminal_success_bonus < 0.0
        or args.full_success_bonus < 0.0
        or args.teacher_prior_scale < 0.0
        or args.parent_update_scale <= 0.0
        or args.mlp_hidden_size <= 0
        or args.mlp_epochs <= 0
        or args.mlp_learning_rate <= 0.0
        or args.mlp_weight_decay < 0.0
        or (args.generation_batch_size is not None and args.generation_batch_size <= 0)
    ):
        parser.error("Invalid reward or ridge parameter")
    if args.teacher_prior_scale > 0.0 and args.teacher_scores is None:
        parser.error("--teacher-prior-scale requires --teacher-scores")
    if args.teacher_scores is not None and args.teacher_prior_scale == 0.0:
        parser.error("--teacher-scores requires a positive --teacher-prior-scale")
    if args.teacher_prior_scale > 0.0 and args.pipeline_weighting != "reward-posterior":
        parser.error("Teacher scores require reward-posterior weighting")
    if args.parent_dir is not None and args.head_type != "analytic":
        parser.error("Sequential parent updates require an analytic head")
    if args.parent_dir is None and args.parent_update_scale != 1.0:
        parser.error("--parent-update-scale requires --parent-dir")

    training_started = time.perf_counter()
    evaluation_batches = [(path, read_jsonl(path)) for path in args.evaluations]
    evaluations = [row for _, rows in evaluation_batches for row in rows]
    guidance = read_jsonl(args.guidance_data)
    normalize_task_id = (
        normalize_all_tools_task_id
        if args.task_id_mode == "toolsandbox-all-tools"
        else str
    )
    guidance_by_id = {
        normalize_task_id(row.get("task_id", row.get("sample_id"))): row
        for row in guidance
    }
    registry = ActionTokenRegistry.from_skills(
        skill for row in guidance for skill in available_tool_names(row)
    )
    teacher_scores = (
        load_teacher_pipeline_scores(args.teacher_scores)
        if args.teacher_scores is not None
        else None
    )
    (
        training_evaluations,
        task_ids,
        training_task_ids,
        heldout_task_ids,
    ) = split_evaluations(
        evaluations, args.heldout_task_id, normalize_task_id=normalize_task_id
    )
    examples, task_diagnostics = build_outcome_prefix_examples(
        training_evaluations,
        guidance_by_id,
        registry,
        reward_field=args.reward_field,
        minimum_reward=args.minimum_reward,
        pipeline_weighting=args.pipeline_weighting,
        reward_temperature=args.reward_temperature,
        reward_power=args.reward_power,
        failed_tool_call_penalty=args.failed_tool_call_penalty,
        terminal_success_bonus=args.terminal_success_bonus,
        full_success_bonus=args.full_success_bonus,
        teacher_scores=teacher_scores,
        teacher_prior_scale=args.teacher_prior_scale,
    )
    if not examples:
        raise ValueError("No positive-reward teacher pipeline is available")
    data_preparation_seconds = time.perf_counter() - training_started

    cuda_tracker = None
    if args.device.startswith("cuda"):
        try:
            import torch

            torch.cuda.reset_peak_memory_stats(args.device)
            cuda_tracker = torch
        except (ImportError, RuntimeError):
            cuda_tracker = None
    model_load_started = time.perf_counter()
    extractor = FrozenQwenActionFeatures(
        args.model,
        registry,
        device=args.device,
        feature_prompt=args.feature_prompt,
        feature_layer=args.feature_layer,
        feature_pooling=args.feature_pooling,
    )
    model_load_seconds = time.perf_counter() - model_load_started
    feature_extraction_started = time.perf_counter()
    features = extractor.extract_batch(
        [str(row["task_text"]) for row in examples],
        [list(row["prefix"]) for row in examples],
        batch_size=args.batch_size,
    )
    feature_extraction_seconds = time.perf_counter() - feature_extraction_started
    targets = np.zeros((len(examples), len(registry.actions)), dtype=np.float64)
    support = np.asarray(
        [float(row["support_weight"]) for row in examples], dtype=np.float64
    )
    for row_index, row in enumerate(examples):
        for action, probability in row["next_action_probabilities"].items():
            targets[row_index, registry.action_index(str(action))] = float(probability)
    parent_provenance = None
    solver_started = time.perf_counter()
    if args.parent_dir is not None:
        head, parent_provenance = load_parent_action_head(
            args.parent_dir,
            registry=registry,
            ridge=args.ridge,
            feature_prompt=args.feature_prompt,
            feature_layer=args.feature_layer,
            feature_pooling=args.feature_pooling,
        )
        head.update_weighted(
            features,
            targets,
            args.parent_update_scale * support / float(np.mean(support)),
        )
    elif args.head_type in {"bp-linear", "bp-mlp"}:
        prior = (
            extractor.action_prior_weights(args.semantic_prior_scale)
            if args.semantic_prior_scale > 0.0
            else None
        )
        common_fit_args = {
            "sample_weights": support,
            "prior_weights": prior,
            "epochs": args.mlp_epochs,
            "learning_rate": args.mlp_learning_rate,
            "weight_decay": args.mlp_weight_decay,
            "seed": args.mlp_seed,
            "device": args.device,
        }
        if args.head_type == "bp-linear":
            head = LinearActionHead.fit(features, targets, **common_fit_args)
        else:
            head = MLPActionHead.fit(
                features,
                targets,
                hidden_size=args.mlp_hidden_size,
                **common_fit_args,
            )
    else:
        scale = np.sqrt(support / float(np.mean(support)))[:, None]
        prior = (
            extractor.action_prior_weights(args.semantic_prior_scale)
            if args.semantic_prior_scale > 0.0
            else None
        )
        head = AnalyticActionHead.fit(
            features * scale,
            targets * scale,
            ridge=args.ridge,
            prior_weights=prior,
            solver=args.analytic_solver,
            device=args.device,
            dtype=args.analytic_dtype,
        )
    solver_seconds = time.perf_counter() - solver_started

    task_rows = [guidance_by_id[task_id] for task_id in task_ids]
    generation_started = time.perf_counter()
    generation_batch_size = args.generation_batch_size or args.batch_size
    task_texts = [str(row["task_text"]) for row in task_rows]
    allowed_indices = [
        registry.active_action_indices(
            available_tool_names(row) - {"end_conversation"}
        )
        for row in task_rows
    ]
    generated: list[list[str]] = []
    generation_seconds_by_task: dict[str, float] = {}
    for start in range(0, len(task_rows), generation_batch_size):
        stop = min(start + generation_batch_size, len(task_rows))
        batch_started = time.perf_counter()
        batch_generated = extractor.generate_batch(
            task_texts[start:stop],
            head,
            max_actions=args.max_actions,
            allowed_indices=allowed_indices[start:stop],
            batch_size=generation_batch_size,
        )
        batch_seconds = time.perf_counter() - batch_started
        generated.extend(batch_generated)
        per_task_seconds = batch_seconds / (stop - start)
        generation_seconds_by_task.update(
            {task_ids[index]: per_task_seconds for index in range(start, stop)}
        )
    generation_seconds = time.perf_counter() - generation_started
    generated_by_task = dict(zip(task_ids, generated, strict=True))
    generation_prefill_tokens_by_task = {
        task_id: extractor.routing_prefill_token_count(str(row["task_text"]))
        for task_id, row in zip(task_ids, task_rows, strict=True)
    }
    generation_action_tokens_by_task = {
        task_id: len(pipeline) + int(len(pipeline) < args.max_actions)
        for task_id, pipeline in generated_by_task.items()
    }
    training_wall_seconds = time.perf_counter() - training_started
    head_training_seconds_excluding_model_load = (
        training_wall_seconds - model_load_seconds - generation_seconds
    )
    peak_cuda_memory_bytes = (
        int(cuda_tracker.cuda.max_memory_allocated(args.device))
        if cuda_tracker is not None
        else None
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    head.save(str(args.output_dir / "action_head.npz"))
    registry.save(args.output_dir / "action_registry.json")
    metrics = {
        "protocol": (
            "prior-centered sequential RLS over new frozen-executor rewards"
            if parent_provenance is not None
            else "outcome-weighted 30B teacher pipelines to frozen small-model ACIL"
        ),
        "claim_scope": "transductive on-task adaptation",
        "generalization_claim": False,
        "reference_pipeline_is_unique_objective": False,
        "timing": {
            "data_preparation_seconds": data_preparation_seconds,
            "model_load_seconds": model_load_seconds,
            "feature_extraction_seconds": feature_extraction_seconds,
            "solver_seconds": solver_seconds,
            "pipeline_generation_seconds": generation_seconds,
            "pipeline_generation_batch_size": generation_batch_size,
            "pipeline_generation_seconds_by_task": generation_seconds_by_task,
            "pipeline_generation_prefill_tokens_by_task": (
                generation_prefill_tokens_by_task
            ),
            "pipeline_generation_action_tokens_by_task": (
                generation_action_tokens_by_task
            ),
            "head_training_seconds_excluding_model_load": (
                head_training_seconds_excluding_model_load
            ),
            "fit_and_postfit_decode_seconds_excluding_model_load": (
                training_wall_seconds - model_load_seconds
            ),
            "reported_training_excludes_model_load": True,
            "reported_training_excludes_postfit_decode": True,
            "training_wall_seconds_before_serialization": training_wall_seconds,
            "peak_cuda_memory_bytes": peak_cuda_memory_bytes,
        },
        "evaluation_inputs": [
            {
                "path": str(path.resolve()),
                "sha256": sha256_file(path),
                "records": len(rows),
            }
            for path, rows in evaluation_batches
        ],
        "guidance_input": {
            "path": str(args.guidance_data.resolve()),
            "sha256": sha256_file(args.guidance_data),
            "records": len(guidance),
        },
        "outcome_records": len(evaluations),
        "executed_outcome_records": sum(
            row.get("execution_status", "ok") == "ok" for row in evaluations
        ),
        "model": str(Path(args.model).expanduser().resolve()),
        "task_id_mode": args.task_id_mode,
        "feature_prompt": args.feature_prompt,
        "feature_layer": args.feature_layer,
        "feature_pooling": args.feature_pooling,
        "reward_field": args.reward_field,
        "minimum_reward": args.minimum_reward,
        "pipeline_weighting": args.pipeline_weighting,
        "reward_temperature": args.reward_temperature,
        "reward_power": args.reward_power,
        "failed_tool_call_penalty": args.failed_tool_call_penalty,
        "terminal_success_bonus": args.terminal_success_bonus,
        "full_success_bonus": args.full_success_bonus,
        "teacher_scores": str(args.teacher_scores) if args.teacher_scores else None,
        "teacher_prior_scale": args.teacher_prior_scale,
        "head_type": args.head_type,
        "ridge": args.ridge,
        "analytic_solver": args.analytic_solver,
        "analytic_dtype": args.analytic_dtype,
        "semantic_prior_scale": args.semantic_prior_scale,
        "parent": parent_provenance,
        "parent_update_scale": args.parent_update_scale,
        "mlp_hidden_size": args.mlp_hidden_size,
        "mlp_epochs": args.mlp_epochs,
        "mlp_learning_rate": args.mlp_learning_rate,
        "mlp_weight_decay": args.mlp_weight_decay,
        "mlp_seed": args.mlp_seed,
        "training_task_ids": training_task_ids,
        "heldout_task_ids": heldout_task_ids,
        "tasks_with_positive_support": len(task_diagnostics),
        "prefix_examples": len(examples),
        "task_diagnostics": task_diagnostics,
        "generated_pipelines": generated_by_task,
        "selected_ids": sorted(
            {
                str(row["conversation_id"])
                for row in guidance
                if row.get("conversation_id") is not None
            }
        ),
    }
    (args.output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    with (args.output_dir / "generated-candidates.jsonl").open(
        "w", encoding="utf-8"
    ) as handle:
        for sample_index, task_id in enumerate(task_ids):
            handle.write(
                json.dumps(
                    {
                        "task_id": task_id,
                        "task_text": guidance_by_id[task_id]["task_text"],
                        "sample_index": sample_index,
                        "pipeline": generated_by_task[task_id],
                        "status": "ok",
                        "planner": "outcome_weighted_acil",
                    },
                    sort_keys=True,
                )
                + "\n"
            )
    print(json.dumps(metrics, sort_keys=True))


def load_parent_action_head(
    parent_dir: Path,
    *,
    registry: ActionTokenRegistry,
    ridge: float,
    feature_prompt: str,
    feature_layer: int,
    feature_pooling: str,
) -> tuple[AnalyticActionHead, dict[str, Any]]:
    head_path = parent_dir / "action_head.npz"
    registry_path = parent_dir / "action_registry.json"
    metrics_path = parent_dir / "metrics.json"
    parent_registry = ActionTokenRegistry.load(registry_path)
    if parent_registry.actions != registry.actions:
        raise ValueError("Parent and current action registries differ")
    head = AnalyticActionHead.load(str(head_path))
    if head.ridge != ridge:
        raise ValueError("Parent and current ridge values differ")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    expected = {
        "head_type": "analytic",
        "feature_prompt": feature_prompt,
        "feature_layer": feature_layer,
        "feature_pooling": feature_pooling,
    }
    for key, value in expected.items():
        if metrics.get(key) != value:
            raise ValueError(f"Parent head {key} differs from the current update")
    return head, {
        "directory": str(parent_dir.resolve()),
        "head_sha256": sha256_file(head_path),
        "registry_sha256": sha256_file(registry_path),
        "metrics_sha256": sha256_file(metrics_path),
    }


def split_evaluations(
    evaluations: Sequence[Mapping[str, Any]],
    heldout_task_ids: Sequence[str],
    *,
    normalize_task_id: Any = None,
) -> tuple[list[Mapping[str, Any]], list[str], list[str], list[str]]:
    if normalize_task_id is None:
        normalize_task_id = normalize_all_tools_task_id
    task_ids = sorted({str(row["task_id"]) for row in evaluations})
    normalized_heldout = sorted(
        {
            normalize_task_id(task_id)
            for task_id in heldout_task_ids
        }
    )
    unknown = sorted(set(normalized_heldout) - set(task_ids))
    if unknown:
        raise ValueError(f"Held-out task IDs are absent from evaluations: {unknown}")
    heldout = set(normalized_heldout)
    training_task_ids = [task_id for task_id in task_ids if task_id not in heldout]
    training_evaluations = [
        row for row in evaluations if str(row["task_id"]) not in heldout
    ]
    return training_evaluations, task_ids, training_task_ids, normalized_heldout


def normalize_all_tools_task_id(task_id: object) -> str:
    normalized = str(task_id)
    if normalized.endswith("_all_tools"):
        return normalized
    return normalized + "_all_tools"


def available_tool_names(row: Mapping[str, Any]) -> set[str]:
    names = set()
    for tool in row.get("available_tools", []):
        if isinstance(tool, Mapping):
            names.add(str(tool["name"]))
        else:
            names.add(str(tool))
    return names


def build_outcome_prefix_examples(
    evaluations: Sequence[Mapping[str, Any]],
    guidance_by_id: Mapping[str, Mapping[str, Any]],
    registry: ActionTokenRegistry,
    *,
    reward_field: str,
    minimum_reward: float,
    pipeline_weighting: str = "raw",
    reward_temperature: float = 0.2,
    reward_power: float = 1.0,
    failed_tool_call_penalty: float = 0.0,
    terminal_success_bonus: float = 0.0,
    full_success_bonus: float = 0.0,
    teacher_scores: Mapping[tuple[str, tuple[str, ...]], float] | None = None,
    teacher_prior_scale: float = 0.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if pipeline_weighting not in {
        "uniform-all",
        "positive-uniform",
        "raw",
        "reward-posterior",
    }:
        raise ValueError(f"Unknown pipeline weighting: {pipeline_weighting}")
    if (
        reward_temperature <= 0.0
        or reward_power <= 0.0
        or failed_tool_call_penalty < 0.0
        or terminal_success_bonus < 0.0
        or full_success_bonus < 0.0
        or teacher_prior_scale < 0.0
    ):
        raise ValueError("Invalid posterior parameter")
    if teacher_prior_scale > 0.0 and teacher_scores is None:
        raise ValueError("Teacher-prior weighting requires teacher scores")
    candidates: dict[str, dict[tuple[str, ...], float]] = defaultdict(dict)
    for row in evaluations:
        if row.get("status", "ok") != "ok":
            continue
        task_id = str(row["task_id"])
        if task_id not in guidance_by_id:
            raise ValueError(f"Evaluation task is absent from guidance data: {task_id}")
        pipeline = tuple(str(action) for action in row.get("pipeline", []))
        if not pipeline:
            continue
        available = available_tool_names(guidance_by_id[task_id])
        if not set(pipeline) <= available:
            raise ValueError("Teacher pipeline uses an unavailable action")
        execution_ok = row.get("execution_status", "ok") == "ok"
        raw_reward = (
            float(row.get(reward_field, 0.0) or 0.0) if execution_ok else 0.0
        )
        reward = shape_outcome_reward(
            raw_reward,
            row,
            reward_power=reward_power,
            failed_tool_call_penalty=failed_tool_call_penalty,
            terminal_success_bonus=terminal_success_bonus,
            full_success_bonus=full_success_bonus,
        )
        if not np.isfinite(reward) or reward < 0.0:
            raise ValueError("Outcome rewards must be finite and non-negative")
        if (
            pipeline_weighting in {"uniform-all", "reward-posterior"}
            or reward > minimum_reward
        ):
            candidates[task_id][pipeline] = max(
                candidates[task_id].get(pipeline, 0.0), reward
            )

    examples = []
    diagnostics: dict[str, Any] = {}
    for task_id, pipeline_rewards in sorted(candidates.items()):
        if max(pipeline_rewards.values(), default=0.0) <= minimum_reward:
            continue
        pipelines, weights = pipeline_weights(
            task_id,
            pipeline_rewards,
            weighting=pipeline_weighting,
            reward_temperature=reward_temperature,
            teacher_scores=teacher_scores,
            teacher_prior_scale=teacher_prior_scale,
        )
        prefix_targets = build_prefix_targets(
            pipelines, weights=weights, end_action=registry.end_action
        )
        for target in prefix_targets:
            examples.append(
                {
                    "task_id": task_id,
                    "task_text": str(guidance_by_id[task_id]["task_text"]),
                    "prefix": target.prefix,
                    "next_action_probabilities": target.next_action_probabilities,
                    "support_weight": target.support_weight,
                }
            )
        diagnostics[task_id] = {
            "positive_pipelines": len(pipelines),
            "reward_mass": float(sum(weights)),
            "maximum_reward": float(max(pipeline_rewards.values())),
            "minimum_reward": float(min(pipeline_rewards.values())),
            "effective_pipeline_weights": {
                " -> ".join(pipeline): float(weight)
                for pipeline, weight in zip(pipelines, weights, strict=True)
            },
            "prefix_states": len(prefix_targets),
        }
    return examples, diagnostics


def shape_outcome_reward(
    raw_reward: float,
    row: Mapping[str, Any],
    *,
    reward_power: float,
    failed_tool_call_penalty: float,
    terminal_success_bonus: float,
    full_success_bonus: float,
) -> float:
    reward = raw_reward**reward_power
    if failed_tool_call_penalty > 0.0:
        if "failed_tool_call_count" not in row or "executed_tool_calls" not in row:
            raise ValueError("Validity penalty requires enriched execution traces")
        call_count = max(1, len(row["executed_tool_calls"]))
        failure_fraction = float(row["failed_tool_call_count"]) / call_count
        reward -= failed_tool_call_penalty * failure_fraction
    if terminal_success_bonus > 0.0:
        if "planned_terminal_action_succeeded" not in row:
            raise ValueError("Terminal bonus requires enriched execution traces")
        reward += terminal_success_bonus * float(
            bool(row["planned_terminal_action_succeeded"])
        )
    if raw_reward >= 1.0:
        reward += full_success_bonus
    return max(0.0, reward)


def pipeline_weights(
    task_id: str,
    pipeline_rewards: Mapping[tuple[str, ...], float],
    *,
    weighting: str,
    reward_temperature: float,
    teacher_scores: Mapping[tuple[str, tuple[str, ...]], float] | None,
    teacher_prior_scale: float,
) -> tuple[list[tuple[str, ...]], list[float]]:
    pipelines = sorted(pipeline_rewards)
    rewards = np.asarray([pipeline_rewards[pipeline] for pipeline in pipelines])
    if weighting in {"uniform-all", "positive-uniform"}:
        return pipelines, np.ones_like(rewards).astype(float).tolist()
    if weighting == "raw":
        return pipelines, rewards.astype(float).tolist()
    if weighting != "reward-posterior":
        raise ValueError(f"Unknown pipeline weighting: {weighting}")
    logits = rewards / reward_temperature
    if teacher_prior_scale > 0.0:
        assert teacher_scores is not None
        missing = [
            pipeline
            for pipeline in pipelines
            if (task_id, pipeline) not in teacher_scores
        ]
        if missing:
            raise ValueError(
                f"Teacher scores do not cover every pipeline for {task_id}: {missing}"
            )
        logits += teacher_prior_scale * np.asarray(
            [teacher_scores[(task_id, pipeline)] for pipeline in pipelines]
        )
    logits -= float(np.max(logits))
    weights = np.exp(np.clip(logits, -30.0, 0.0))
    weights /= float(np.sum(weights))
    return pipelines, weights.astype(float).tolist()


def load_teacher_pipeline_scores(
    path: Path,
) -> dict[tuple[str, tuple[str, ...]], float]:
    scores: dict[tuple[str, tuple[str, ...]], float] = {}
    for row in read_jsonl(path):
        if row.get("status") != "ok":
            continue
        if row.get("teacher_score_role") != "sequence_prior_only":
            raise ValueError("Teacher scores must be marked sequence_prior_only")
        if row.get("gold_anchor_included") is not False:
            raise ValueError("Teacher scores must not use a gold pipeline anchor")
        candidates = row.get("candidates")
        values = row.get("scores")
        if not isinstance(candidates, list) or not isinstance(values, list):
            raise ValueError("Malformed teacher score row")
        if len(candidates) != len(values):
            raise ValueError("Teacher candidates and scores have different lengths")
        task_id = str(row["task_id"])
        for candidate, value in zip(candidates, values, strict=True):
            pipeline = tuple(map(str, candidate["pipeline"]))
            score = float(value)
            if not np.isfinite(score) or not 0.0 <= score <= 1.0:
                raise ValueError("Teacher scores must be finite and in [0, 1]")
            key = (task_id, pipeline)
            if key in scores:
                raise ValueError("Duplicate teacher score for one task pipeline")
            scores[key] = score
    if not scores:
        raise ValueError("No valid teacher pipeline scores were loaded")
    return scores


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    main()
