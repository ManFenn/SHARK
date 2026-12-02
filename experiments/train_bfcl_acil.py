#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from cag.model.action_tokens import ActionTokenRegistry
from cag.model.analytic_action_head import AnalyticActionHead
from cag.model.prefix_targets import build_prefix_targets
from cag.model.qwen_action_features import FrozenQwenActionFeatures


@dataclass(frozen=True)
class AcilExample:
    sample_id: str
    task_text: str
    prefix: tuple[str, ...]
    next_action_probabilities: tuple[tuple[str, float], ...]
    active_skills: frozenset[str]

    @property
    def next_action(self) -> str:
        if len(self.next_action_probabilities) != 1:
            raise ValueError("Example has multiple supported next actions")
        return self.next_action_probabilities[0][0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--device")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--prior-head-dir",
        type=Path,
        help="Optional existing head used as the center of ridge regularization",
    )
    parser.add_argument("--ridge", type=float, action="append", required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-actions", type=int, default=12)
    parser.add_argument("--feature-layer", type=int, default=-1)
    parser.add_argument(
        "--feature-prompt", choices=("raw", "routing"), default="raw"
    )
    args = parser.parse_args()

    train_rows = _read_jsonl(args.train)
    validation_rows = _read_jsonl(args.validation)
    all_rows = train_rows + validation_rows
    registry = ActionTokenRegistry.from_skills(
        [tool["name"] for row in all_rows for tool in row["available_tools"]]
    )
    prior_weights = (
        load_prior_head_weights(args.prior_head_dir, registry)
        if args.prior_head_dir is not None
        else None
    )
    train_examples = build_examples(train_rows, registry)
    validation_examples = build_examples(validation_rows, registry)
    extractor = FrozenQwenActionFeatures(
        args.model,
        registry,
        device=args.device,
        feature_prompt=args.feature_prompt,
        feature_layer=args.feature_layer,
    )
    feature_contract = build_feature_contract(
        model=args.model,
        feature_prompt=args.feature_prompt,
        feature_layer=args.feature_layer,
        registry=registry,
        extractor=extractor,
        train_path=args.train,
        validation_path=args.validation,
    )
    train_features = extractor.extract_batch(
        [example.task_text for example in train_examples],
        [example.prefix for example in train_examples],
        batch_size=args.batch_size,
    )
    validation_features = extractor.extract_batch(
        [example.task_text for example in validation_examples],
        [example.prefix for example in validation_examples],
        batch_size=args.batch_size,
    )
    train_targets = target_matrix(train_examples, registry)
    validation_targets = target_matrix(validation_examples, registry)
    train_masks = allowed_action_mask(train_examples, registry)
    validation_masks = allowed_action_mask(validation_examples, registry)

    candidates: list[dict[str, Any]] = []
    heads: dict[float, AnalyticActionHead] = {}
    for ridge in args.ridge:
        head = AnalyticActionHead.fit(
            train_features,
            train_targets,
            ridge=ridge,
            prior_weights=prior_weights,
        )
        heads[ridge] = head
        metrics = prefix_metrics(
            head.scores(validation_features), validation_targets, validation_masks
        )
        generated = generate_rows(
            validation_rows, extractor, head, registry, args.max_actions
        )
        candidates.append(
            {
                "ridge": ridge,
                **{f"validation_{key}": value for key, value in metrics.items()},
                "validation_pipeline_exact": pipeline_exact(
                    validation_rows, generated
                ),
            }
        )
    selected = select_candidate(candidates)
    head = heads[float(selected["ridge"])]
    semantic_head = AnalyticActionHead(
        weights=extractor.action_prior_weights(1.0),
        precision=np.empty((0, 0), dtype=np.float64),
        ridge=1.0,
    )
    frequency_head = AnalyticActionHead(
        weights=frequency_prior_weights(train_targets, train_features.shape[1]),
        precision=np.empty((0, 0), dtype=np.float64),
        ridge=1.0,
    )
    train_generated = generate_rows(
        train_rows, extractor, head, registry, args.max_actions
    )
    validation_generated = generate_rows(
        validation_rows, extractor, head, registry, args.max_actions
    )
    baselines: dict[str, Any] = {}
    for name, baseline_head in (
        ("semantic_prior", semantic_head),
        ("global_frequency", frequency_head),
    ):
        baseline_generated = generate_rows(
            validation_rows,
            extractor,
            baseline_head,
            registry,
            args.max_actions,
        )
        baselines[name] = {
            **prefix_metrics(
                baseline_head.scores(validation_features),
                validation_targets,
                validation_masks,
            ),
            "pipeline_exact": pipeline_exact(validation_rows, baseline_generated),
        }
    result = {
        "protocol": "BFCL conversation-grouped train/validation; heldout unread",
        "heldout_read": False,
        "model": args.model,
        "weight_prior": (
            str(args.prior_head_dir.resolve())
            if args.prior_head_dir is not None
            else None
        ),
        "feature_prompt": args.feature_prompt,
        "feature_layer": args.feature_layer,
        "feature_contract": feature_contract,
        "actions": len(registry.actions),
        "train_records": len(train_rows),
        "validation_records": len(validation_rows),
        "train_prefix_examples": len(train_examples),
        "validation_prefix_examples": len(validation_examples),
        "selection_rule": (
            "validation pipeline exact, next-action top1, top5, lower mean rank, "
            "then stronger ridge"
        ),
        "selected": selected,
        "candidates": candidates,
        "validation_baselines": baselines,
        "train": {
            **prefix_metrics(head.scores(train_features), train_targets, train_masks),
            "pipeline_exact": pipeline_exact(train_rows, train_generated),
        },
        "validation": {
            **prefix_metrics(
                head.scores(validation_features),
                validation_targets,
                validation_masks,
            ),
            "pipeline_exact": pipeline_exact(validation_rows, validation_generated),
        },
        "generated_pipelines": {
            "train": train_generated,
            "validation": validation_generated,
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    head.save(str(args.output_dir / "action_head.npz"))
    registry.save(args.output_dir / "action_registry.json")
    np.savez_compressed(
        args.output_dir / "feature_cache.npz",
        train_features=train_features,
        train_targets=train_targets,
        train_masks=train_masks,
        validation_features=validation_features,
        validation_targets=validation_targets,
        validation_masks=validation_masks,
        train_task_ids=np.asarray([example.sample_id for example in train_examples]),
        validation_task_ids=np.asarray(
            [example.sample_id for example in validation_examples]
        ),
        actions=np.asarray(registry.actions),
        feature_contract_json=np.asarray(
            json.dumps(feature_contract, sort_keys=True, separators=(",", ":"))
        ),
    )
    (args.output_dir / "metrics.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "selected": selected,
                "train": result["train"],
                "validation": result["validation"],
                "validation_baselines": baselines,
                "heldout_read": False,
            },
            sort_keys=True,
        )
    )


def build_feature_contract(
    *,
    model: str,
    feature_prompt: str,
    feature_layer: int,
    registry: ActionTokenRegistry,
    extractor: FrozenQwenActionFeatures,
    train_path: Path,
    validation_path: Path,
) -> dict[str, Any]:
    action_tokens = registry.additional_tokens
    token_ids = extractor.tokenizer.convert_tokens_to_ids(list(action_tokens))
    return {
        "version": 1,
        "model_path": str(Path(model).expanduser().resolve()),
        "model_identity_sha256": local_feature_model_identity_sha256(
            Path(model).expanduser().resolve()
        ),
        "feature_prompt": feature_prompt,
        "feature_layer": feature_layer,
        "registry_sha256": registry_sha256(registry),
        "action_tokens": list(action_tokens),
        "action_token_ids": [int(value) for value in token_ids],
        "train_data_sha256": sha256_file(train_path),
        "development_data_sha256": sha256_file(validation_path),
    }


def registry_sha256(registry: ActionTokenRegistry) -> str:
    payload = json.dumps(
        registry.to_dict(), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def local_feature_model_identity_sha256(model_path: Path) -> str:
    identity_files = [
        model_path / name
        for name in (
            "config.json",
            "generation_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
        )
        if (model_path / name).is_file()
    ]
    if not identity_files:
        raise FileNotFoundError(f"No model identity files found in {model_path}")
    digest = hashlib.sha256()
    for path in identity_files:
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    for path in sorted(model_path.glob("*.safetensors")):
        stat = path.stat()
        digest.update(path.name.encode("utf-8"))
        digest.update(f":{stat.st_size}:{stat.st_mtime_ns}".encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def build_examples(
    rows: list[dict[str, Any]], registry: ActionTokenRegistry
) -> list[AcilExample]:
    examples: list[AcilExample] = []
    for row in rows:
        active = frozenset(tool["name"] for tool in row["available_tools"])
        pipelines = row.get("valid_pipelines", [row["pipeline"]])
        for pipeline in pipelines:
            unknown_pipeline = set(pipeline) - active
            if unknown_pipeline:
                raise ValueError(
                    f"Gold pipeline uses unavailable tools for {row['sample_id']}: "
                    f"{sorted(unknown_pipeline)}"
                )
        for target in build_prefix_targets(
            pipelines,
            weights=row.get("valid_pipeline_weights"),
            end_action=registry.end_action,
        ):
            examples.append(
                AcilExample(
                    sample_id=row["sample_id"],
                    task_text=row["task_text"],
                    prefix=target.prefix,
                    next_action_probabilities=tuple(
                        target.next_action_probabilities.items()
                    ),
                    active_skills=active,
                )
            )
    return examples


def target_matrix(
    examples: list[AcilExample], registry: ActionTokenRegistry
) -> np.ndarray:
    targets = np.zeros((len(examples), len(registry.actions)), dtype=np.float64)
    for index, example in enumerate(examples):
        for action, probability in example.next_action_probabilities:
            targets[index, registry.action_index(action)] = probability
    return targets


def allowed_action_mask(
    examples: list[AcilExample], registry: ActionTokenRegistry
) -> np.ndarray:
    mask = np.zeros((len(examples), len(registry.actions)), dtype=bool)
    for index, example in enumerate(examples):
        mask[index, registry.active_action_indices(set(example.active_skills))] = True
    return mask


def prefix_metrics(
    scores: np.ndarray, targets: np.ndarray, allowed_mask: np.ndarray
) -> dict[str, float | int]:
    masked_scores = np.where(allowed_mask, scores, -np.inf)
    ranking = np.argsort(-masked_scores, axis=1, kind="stable")
    target_mask = targets > 0
    ranks = np.asarray(
        [
            int(np.flatnonzero(supported[ranked])[0]) + 1
            for ranked, supported in zip(ranking, target_mask, strict=True)
        ]
    )
    return {
        "examples": len(scores),
        "next_action_top1": float(np.mean(ranks <= 1)),
        "next_action_top5": float(np.mean(ranks <= 5)),
        "target_mean_rank": float(np.mean(ranks)),
    }


def frequency_prior_weights(
    train_targets: np.ndarray, feature_dimension: int
) -> np.ndarray:
    counts = train_targets.sum(axis=0)
    weights = np.zeros((feature_dimension, train_targets.shape[1]), dtype=np.float64)
    weights[-1] = np.log1p(counts)
    return weights


def load_prior_head_weights(
    head_dir: Path, registry: ActionTokenRegistry
) -> np.ndarray:
    prior_registry = ActionTokenRegistry.load(head_dir / "action_registry.json")
    if prior_registry.actions != registry.actions:
        raise ValueError("Prior head action registry does not match training registry")
    prior_head = AnalyticActionHead.load(str(head_dir / "action_head.npz"))
    if prior_head.weights.shape[1] != len(registry.actions):
        raise ValueError("Prior head weights do not match its action registry")
    return prior_head.weights


def generate_rows(
    rows: list[dict[str, Any]],
    extractor: FrozenQwenActionFeatures,
    head: AnalyticActionHead,
    registry: ActionTokenRegistry,
    max_actions: int,
) -> dict[str, list[str]]:
    pipelines = extractor.generate_batch(
        [row["task_text"] for row in rows],
        head,
        max_actions=max_actions,
        allowed_indices=[
            registry.active_action_indices(
                {tool["name"] for tool in row["available_tools"]}
            )
            for row in rows
        ],
    )
    return {
        row["sample_id"]: pipeline
        for row, pipeline in zip(rows, pipelines, strict=True)
    }


def pipeline_exact(
    rows: list[dict[str, Any]], generated: dict[str, list[str]]
) -> float:
    if not rows:
        return 0.0
    return float(
        np.mean(
            [
                generated[row["sample_id"]]
                in row.get("valid_pipelines", [row["pipeline"]])
                for row in rows
            ]
        )
    )


def select_candidate(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    if not candidates:
        raise ValueError("At least one ridge candidate is required")
    return max(
        candidates,
        key=lambda row: (
            row["validation_pipeline_exact"],
            row["validation_next_action_top1"],
            row["validation_next_action_top5"],
            -row["validation_target_mean_rank"],
            row["ridge"],
        ),
    )


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


if __name__ == "__main__":
    main()
