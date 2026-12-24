#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from cag.model.action_tokens import ActionTokenRegistry
from cag.model.qwen_action_features import FrozenQwenActionFeatures
from train_bfcl_acil import allowed_action_mask, build_examples, target_matrix


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--heldout", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timing-output", type=Path)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--feature-layer", type=int, default=-1)
    parser.add_argument(
        "--feature-prompt", choices=("raw", "routing"), default="raw"
    )
    parser.add_argument(
        "--reuse-train-validation-cache",
        type=Path,
        help="Reuse compatible train/validation features and extract heldout only",
    )
    parser.add_argument(
        "--reuse-all-feature-cache",
        type=Path,
        help="Reuse compatible train, validation, and heldout features",
    )
    args = parser.parse_args()
    if (
        args.reuse_train_validation_cache is not None
        and args.reuse_all_feature_cache is not None
    ):
        parser.error("The two feature-cache reuse options are mutually exclusive")

    wall_started = time.perf_counter()
    data_preparation_started = time.perf_counter()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    rows = {
        "train": read_jsonl(args.train),
        "validation": read_jsonl(args.validation),
        "heldout": read_jsonl(args.heldout),
    }
    registry = ActionTokenRegistry.from_skills(
        sorted(manifest["tool_introduction_phase"])
    )
    examples = {split: build_examples(items, registry) for split, items in rows.items()}
    targets = {
        split: target_matrix(items, registry) for split, items in examples.items()
    }
    masks = {
        split: allowed_action_mask(items, registry) for split, items in examples.items()
    }
    canonical = {
        split: canonical_metadata(rows[split], examples[split], registry)
        for split in rows
    }
    data_preparation_seconds = time.perf_counter() - data_preparation_started

    features: dict[str, np.ndarray] = {}
    reuse_path = args.reuse_all_feature_cache or args.reuse_train_validation_cache
    reused_splits: tuple[str, ...] = ()
    if reuse_path is not None:
        reused = np.load(reuse_path)
        reused_splits = (
            ("train", "validation", "heldout")
            if args.reuse_all_feature_cache is not None
            else ("train", "validation")
        )
        validate_reused_cache(
            reused,
            examples,
            targets,
            masks,
            registry,
            reused_splits,
            model=args.model,
            feature_layer=args.feature_layer,
            feature_prompt=args.feature_prompt,
        )
        features["train"] = reused["train_features"]
        features["validation"] = reused["validation_features"]
        if args.reuse_all_feature_cache is not None:
            features["heldout"] = reused["heldout_features"]
    extractor = None
    model_load_seconds = 0.0
    feature_extraction_seconds = {split: 0.0 for split in rows}
    for split in rows:
        if split in features:
            continue
        if extractor is None:
            model_load_started = time.perf_counter()
            extractor = FrozenQwenActionFeatures(
                args.model,
                registry,
                device=args.device,
                feature_prompt=args.feature_prompt,
                feature_layer=args.feature_layer,
            )
            model_load_seconds = time.perf_counter() - model_load_started
        extraction_started = time.perf_counter()
        features[split] = extractor.extract_batch(
            [example.task_text for example in examples[split]],
            [example.prefix for example in examples[split]],
            batch_size=args.batch_size,
        )
        feature_extraction_seconds[split] = time.perf_counter() - extraction_started

    payload: dict[str, Any] = {
        "actions": np.asarray(registry.actions),
        "model": np.asarray(str(Path(args.model).expanduser().resolve())),
        "feature_layer": np.asarray(args.feature_layer),
        "feature_prompt": np.asarray(args.feature_prompt),
        "manifest_sha256": np.asarray(manifest["manifest_sha256"]),
    }
    for split in rows:
        payload.update(
            {
                f"{split}_features": features[split],
                f"{split}_targets": targets[split],
                f"{split}_masks": masks[split],
                f"{split}_sample_ids": np.asarray(
                    [example.sample_id for example in examples[split]]
                ),
                f"{split}_prefixes": np.asarray(
                    [json.dumps(example.prefix) for example in examples[split]]
                ),
                f"{split}_canonical_mask": canonical[split][0],
                f"{split}_canonical_targets": canonical[split][1],
            }
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **payload)
    if args.timing_output is not None:
        timing = {
            "protocol": "frozen-backbone continual feature extraction",
            "data_preparation_seconds": data_preparation_seconds,
            "model_load_seconds": model_load_seconds,
            "feature_extraction_seconds_by_split": feature_extraction_seconds,
            "training_feature_extraction_seconds_excluding_model_load": (
                feature_extraction_seconds["train"]
            ),
            "wall_seconds": time.perf_counter() - wall_started,
            "reused_splits": list(reused_splits),
            "reuse_source": str(reuse_path) if reuse_path is not None else None,
            "model_load_included_in_reported_training": False,
            "validation_and_heldout_included_in_reported_training": False,
        }
        args.timing_output.parent.mkdir(parents=True, exist_ok=True)
        args.timing_output.write_text(
            json.dumps(timing, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "model": str(args.model),
                "actions": len(registry.actions),
                "examples": {split: len(items) for split, items in examples.items()},
                "reused_splits": list(reused_splits),
            },
            sort_keys=True,
        )
    )


def canonical_metadata(
    rows: list[dict[str, Any]], examples: list[Any], registry: ActionTokenRegistry
) -> tuple[np.ndarray, np.ndarray]:
    canonical: dict[tuple[str, tuple[str, ...]], str] = {}
    for row in rows:
        pipeline = tuple(map(str, row["pipeline"]))
        for index in range(len(pipeline) + 1):
            canonical[(str(row["sample_id"]), pipeline[:index])] = (
                pipeline[index] if index < len(pipeline) else registry.end_action
            )
    selected = np.zeros(len(examples), dtype=bool)
    targets = np.zeros((len(examples), len(registry.actions)), dtype=np.float64)
    for index, example in enumerate(examples):
        action = canonical.get((example.sample_id, example.prefix))
        if action is None:
            continue
        selected[index] = True
        targets[index, registry.action_index(action)] = 1.0
    expected = sum(len(row["pipeline"]) + 1 for row in rows)
    if int(np.sum(selected)) != expected:
        raise ValueError("Canonical prefixes do not align with ACIL examples")
    return selected, targets


def validate_reused_cache(
    cache: Any,
    examples: dict[str, list[Any]],
    targets: dict[str, np.ndarray],
    masks: dict[str, np.ndarray],
    registry: ActionTokenRegistry,
    splits: tuple[str, ...],
    *,
    model: str,
    feature_layer: int,
    feature_prompt: str,
) -> None:
    np.testing.assert_array_equal(cache["actions"].astype(str), registry.actions)
    expected_model = str(Path(model).expanduser().resolve())
    if "model" in cache.files:
        actual_model = str(cache["model"].item())
        actual_layer = int(cache["feature_layer"].item())
        actual_prompt = str(cache["feature_prompt"].item())
    elif "feature_contract_json" in cache.files:
        contract = json.loads(str(cache["feature_contract_json"].item()))
        actual_model = str(Path(contract["model_path"]).expanduser().resolve())
        actual_layer = int(contract["feature_layer"])
        actual_prompt = str(contract["feature_prompt"])
    else:
        raise ValueError("Reusable cache has no feature contract")
    if (actual_model, actual_layer, actual_prompt) != (
        expected_model,
        feature_layer,
        feature_prompt,
    ):
        raise ValueError("Reusable cache feature contract does not match")
    for split in splits:
        id_key = (
            f"{split}_sample_ids"
            if f"{split}_sample_ids" in cache.files
            else f"{split}_task_ids"
        )
        np.testing.assert_array_equal(
            cache[id_key].astype(str),
            [example.sample_id for example in examples[split]],
        )
        np.testing.assert_allclose(cache[f"{split}_targets"], targets[split])
        np.testing.assert_array_equal(cache[f"{split}_masks"], masks[split])


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


if __name__ == "__main__":
    main()
