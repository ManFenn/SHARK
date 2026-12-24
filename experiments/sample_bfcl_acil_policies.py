#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from cag.model.action_tokens import ActionTokenRegistry
from cag.model.analytic_action_head import AnalyticActionHead
from cag.model.qwen_action_features import (
    FrozenQwenActionFeatures,
    raw_action_probabilities,
)
from cag.planning.stratified_sampling import (
    balance_heuristic_plan_weights,
    rank_spread_action_indices,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pipeline-data", type=Path, required=True)
    parser.add_argument(
        "--selection-summary",
        type=Path,
        help="Optional JSON file with selected_ids; omit to sample the full split",
    )
    parser.add_argument("--head-dir", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument(
        "--root-stratified-samples",
        type=int,
        default=0,
        help="Number of samples assigned forced root-action proposal components",
    )
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument(
        "--policy-transform",
        choices=("standardized_softmax", "raw_softmax"),
        default="standardized_softmax",
    )
    parser.add_argument("--seed", type=int, default=20260718)
    parser.add_argument("--max-actions", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.samples <= 1:
        parser.error("--samples must be greater than one for grouped RL")
    if not 0 <= args.root_stratified_samples < args.samples:
        parser.error("--root-stratified-samples must be in [0, samples)")
    if args.root_stratified_samples and args.policy_transform != "raw_softmax":
        parser.error("Root-stratified sampling requires --policy-transform raw_softmax")

    rows = read_jsonl(args.pipeline_data)
    if args.selection_summary is None:
        selected_ids = sorted({str(row["conversation_id"]) for row in rows})
    else:
        selection = json.loads(args.selection_summary.read_text(encoding="utf-8"))
        selected_ids = list(selection["selected_ids"])
    selected = [row for row in rows if row["conversation_id"] in set(selected_ids)]
    if {row["conversation_id"] for row in selected} != set(selected_ids):
        raise ValueError("Pipeline data does not cover every selected conversation")
    registry = ActionTokenRegistry.load(args.head_dir / "action_registry.json")
    head = AnalyticActionHead.load(str(args.head_dir / "action_head.npz"))
    policy_manifest = build_policy_manifest(
        args.head_dir,
        args.model,
        temperature=args.temperature,
        max_actions=args.max_actions,
        policy_transform=args.policy_transform,
        feature_batch_size=args.batch_size,
    )
    extractor = FrozenQwenActionFeatures(
        args.model, registry, device=args.device, feature_prompt="raw"
    )
    tasks = [row["task_text"] for row in selected]
    allowed_indices = [
        registry.active_action_indices(
            {tool["name"] for tool in row["available_tools"]}
        )
        for row in selected
    ]

    root_probabilities = (
        root_action_probabilities(
            extractor,
            head,
            tasks,
            allowed_indices,
            temperature=args.temperature,
            batch_size=args.batch_size,
        )
        if args.root_stratified_samples
        else [{} for _ in selected]
    )
    proposal_components, forced_first_actions = build_root_stratified_components(
        selected,
        root_probabilities,
        samples=args.samples,
        forced_samples=args.root_stratified_samples,
        end_action_index=registry.actions.index(registry.end_action),
    )
    proposal_mode = (
        "defensive_root_stratified_mis"
        if args.root_stratified_samples
        else "incumbent_iid"
    )
    proposal_design_fingerprint = proposal_fingerprint(
        selected, proposal_components, proposal_mode
    )

    sample_maps = []
    traces = []
    feature_sidecars = []
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for sample_index in range(args.samples):
        generated = extractor.sample_batch(
            tasks,
            head,
            temperature=args.temperature,
            seed=args.seed + sample_index,
            max_actions=args.max_actions,
            allowed_indices=allowed_indices,
            forced_first_action_indices=forced_first_actions[sample_index],
            batch_size=args.batch_size,
            policy_transform=args.policy_transform,
            record_features=True,
        )
        feature_sidecars.append(
            write_policy_feature_sidecar(
                args.output_dir / f"sample-{sample_index}-features.npz",
                selected,
                generated,
            )
        )
        mapping = {
            row["sample_id"]: result["pipeline"]
            for row, result in zip(selected, generated, strict=True)
        }
        trace_mapping = {
            row["sample_id"]: result
            for row, result in zip(selected, generated, strict=True)
        }
        sample_maps.append(mapping)
        traces.append(trace_mapping)

    proposal_summary = annotate_proposal_importance(
        selected,
        traces,
        root_probabilities,
        proposal_components,
        proposal_mode=proposal_mode,
    )
    for sample_index, (mapping, trace_mapping, feature_sidecar) in enumerate(
        zip(sample_maps, traces, feature_sidecars, strict=True)
    ):
        payload = {
            "protocol": "sampled ACIL action-token policy for grouped executor RL",
            "heldout_read": False,
            "evaluation_split": "train",
            "selected_ids": selected_ids,
            "sample_index": sample_index,
            "temperature": args.temperature,
            "policy_transform": args.policy_transform,
            "seed": args.seed + sample_index,
            "proposal_mode": proposal_mode,
            "proposal_design_fingerprint": proposal_design_fingerprint,
            "proposal_component_index": sample_index,
            "proposal_component_forced_roots": proposal_component_payload(
                selected, proposal_components[sample_index]
            ),
            "root_stratified_samples": args.root_stratified_samples,
            "defensive_samples": args.samples - args.root_stratified_samples,
            **feature_sidecar,
            **policy_manifest,
            "generated_pipelines": {"train": mapping},
            "traces": {"train": trace_mapping},
        }
        (args.output_dir / f"sample-{sample_index}.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    summary = summarize_samples(selected, sample_maps, traces)
    summary.update(
        {
            "samples": args.samples,
            "temperature": args.temperature,
            "policy_transform": args.policy_transform,
            "selected_conversations": len(selected_ids),
            "turns": len(selected),
            "proposal_mode": proposal_mode,
            "proposal_design_fingerprint": proposal_design_fingerprint,
            **proposal_summary,
        }
    )
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, sort_keys=True))


def root_action_probabilities(
    extractor: FrozenQwenActionFeatures,
    head: Any,
    tasks: Sequence[str],
    allowed_indices: Sequence[tuple[int, ...]],
    *,
    temperature: float,
    batch_size: int,
) -> list[dict[int, float]]:
    features = extractor.extract_batch(
        tasks, [() for _ in tasks], batch_size=batch_size
    )
    scores = head.scores(features)
    result = []
    for row, allowed_values in zip(scores, allowed_indices, strict=True):
        allowed = np.asarray(allowed_values, dtype=np.int64)
        probabilities = raw_action_probabilities(row[allowed], temperature)
        result.append(
            {
                int(action): float(probability)
                for action, probability in zip(allowed, probabilities, strict=True)
            }
        )
    return result


def build_root_stratified_components(
    rows: Sequence[Mapping[str, Any]],
    root_probabilities: Sequence[Mapping[int, float]],
    *,
    samples: int,
    forced_samples: int,
    end_action_index: int,
) -> tuple[list[dict[str, dict[int, int]]], list[list[int | None]]]:
    """Build equally allocated defensive and forced-root proposal components."""

    if len(rows) != len(root_probabilities):
        raise ValueError("Every turn must have root probabilities")
    if not 0 <= forced_samples < samples:
        raise ValueError("At least one defensive incumbent component is required")
    components: list[dict[str, dict[int, int]]] = [
        {} for _ in range(samples)
    ]
    forced_actions: list[list[int | None]] = [
        [None] * len(rows) for _ in range(samples)
    ]
    if forced_samples == 0:
        return components, forced_actions

    grouped_indices: dict[str, list[int]] = defaultdict(list)
    for row_index, row in enumerate(rows):
        grouped_indices[str(row["conversation_id"])].append(row_index)
    first_forced_component = samples - forced_samples
    for conversation_id, row_indices in grouped_indices.items():
        assignments: dict[int, list[int]] = defaultdict(list)
        for offset in range(forced_samples):
            assignments[offset % len(row_indices)].append(offset)
        for local_turn, offsets in assignments.items():
            row_index = row_indices[local_turn]
            available = len(
                [
                    action
                    for action in root_probabilities[row_index]
                    if action != end_action_index
                ]
            )
            if available == 0:
                raise ValueError("Forced-root sampling requires a non-END action")
            strata = rank_spread_action_indices(
                root_probabilities[row_index],
                min(len(offsets), available),
                excluded_indices=(end_action_index,),
            )
            for position, offset in enumerate(offsets):
                action = strata[position % len(strata)]
                component_index = first_forced_component + offset
                components[component_index].setdefault(conversation_id, {})[
                    local_turn
                ] = action
                forced_actions[component_index][row_index] = action
    return components, forced_actions


def annotate_proposal_importance(
    rows: Sequence[Mapping[str, Any]],
    traces: Sequence[Mapping[str, dict[str, Any]]],
    root_probabilities: Sequence[Mapping[int, float]],
    proposal_components: Sequence[Mapping[str, Mapping[int, int]]],
    *,
    proposal_mode: str,
) -> dict[str, float | int]:
    if proposal_mode == "incumbent_iid":
        return {}
    if len(traces) != len(proposal_components):
        raise ValueError("One trace sample is required per proposal component")
    grouped_indices: dict[str, list[int]] = defaultdict(list)
    for row_index, row in enumerate(rows):
        grouped_indices[str(row["conversation_id"])].append(row_index)

    diagnostics = []
    all_weights = []
    for conversation_id, row_indices in grouped_indices.items():
        sampled_roots = []
        for trace_mapping in traces:
            roots = []
            for row_index in row_indices:
                steps = trace_mapping[str(rows[row_index]["sample_id"])]["steps"]
                if not steps:
                    raise ValueError("Every sampled turn must contain a root decision")
                roots.append(int(steps[0]["action_index"]))
            sampled_roots.append(roots)
        weights, summary = balance_heuristic_plan_weights(
            sampled_roots,
            [root_probabilities[index] for index in row_indices],
            [component.get(conversation_id, {}) for component in proposal_components],
        )
        diagnostics.append(summary)
        all_weights.extend(map(float, weights))
        for sample_index, weight in enumerate(weights):
            component = proposal_components[sample_index].get(conversation_id, {})
            for local_turn, row_index in enumerate(row_indices):
                trace_mapping = traces[sample_index]
                trace = trace_mapping[str(rows[row_index]["sample_id"])]
                trace.update(
                    {
                        "proposal_mode": proposal_mode,
                        "proposal_component_index": sample_index,
                        "proposal_importance_weight": float(weight),
                        "proposal_mixture_density_ratio": float(1.0 / weight),
                        "proposal_forced_root_action_index": component.get(local_turn),
                    }
                )
    weights_array = np.asarray(all_weights, dtype=np.float64)
    return {
        "proposal_conversations": len(diagnostics),
        "minimum_importance_weight": float(np.min(weights_array)),
        "maximum_importance_weight": float(np.max(weights_array)),
        "mean_importance_effective_sample_size": float(
            np.mean([row["importance_effective_sample_size"] for row in diagnostics])
        ),
    }


def proposal_component_payload(
    rows: Sequence[Mapping[str, Any]],
    component: Mapping[str, Mapping[int, int]],
) -> dict[str, int]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["conversation_id"])].append(row)
    return {
        str(grouped[conversation_id][turn]["sample_id"]): int(action)
        for conversation_id, forced_roots in component.items()
        for turn, action in forced_roots.items()
    }


def proposal_fingerprint(
    rows: Sequence[Mapping[str, Any]],
    components: Sequence[Mapping[str, Mapping[int, int]]],
    proposal_mode: str,
) -> str:
    payload = {
        "mode": proposal_mode,
        "components": [proposal_component_payload(rows, value) for value in components],
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()


def summarize_samples(
    rows: Sequence[Mapping[str, Any]],
    sample_maps: Sequence[Mapping[str, Sequence[str]]],
    traces: Sequence[Mapping[str, Mapping[str, Any]]],
) -> dict[str, Any]:
    unique_counts = []
    exact = 0
    lengths = []
    unterminated = 0
    by_conversation: dict[str, set[tuple[tuple[str, ...], ...]]] = defaultdict(set)
    for row in rows:
        sample_id = str(row["sample_id"])
        pipelines = [tuple(mapping[sample_id]) for mapping in sample_maps]
        unique_counts.append(len(set(pipelines)))
        exact += sum(list(pipeline) == row["pipeline"] for pipeline in pipelines)
        lengths.extend(len(pipeline) for pipeline in pipelines)
        unterminated += sum(
            not trace[sample_id]["terminated"] for trace in traces
        )
    for mapping in sample_maps:
        grouped: dict[str, list[tuple[str, ...]]] = defaultdict(list)
        for row in rows:
            grouped[row["conversation_id"]].append(tuple(mapping[row["sample_id"]]))
        for conversation_id, pipelines in grouped.items():
            by_conversation[conversation_id].add(tuple(pipelines))
    total = len(rows) * len(sample_maps)
    return {
        "mean_unique_pipelines_per_turn": sum(unique_counts) / len(unique_counts),
        "turns_with_policy_variation": sum(count > 1 for count in unique_counts),
        "conversations_with_policy_variation": sum(
            len(values) > 1 for values in by_conversation.values()
        ),
        "reference_pipeline_exact": exact / total,
        "mean_pipeline_length": sum(lengths) / len(lengths),
        "unterminated_rate": unterminated / total,
    }


def build_policy_manifest(
    head_dir: Path,
    model: str,
    *,
    temperature: float,
    max_actions: int,
    policy_transform: str = "standardized_softmax",
    feature_batch_size: int,
) -> dict[str, Any]:
    if feature_batch_size <= 0:
        raise ValueError("feature_batch_size must be positive")
    manifest = {
        "head_sha256": sha256_file(head_dir / "action_head.npz"),
        "registry_sha256": sha256_file(head_dir / "action_registry.json"),
        "model": str(Path(model).expanduser().resolve()),
        "max_actions": max_actions,
        "policy_transform": policy_transform,
        "feature_batch_size": feature_batch_size,
    }
    payload = {**manifest, "temperature": temperature}
    manifest["policy_fingerprint"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return manifest


def write_policy_feature_sidecar(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
    generated: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    sample_ids = []
    step_indices = []
    features = []
    for row, result in zip(rows, generated, strict=True):
        sample_id = str(row["sample_id"])
        for step_index, step in enumerate(result["steps"]):
            if "feature" not in step:
                raise ValueError(f"Sampled step lacks its policy feature: {sample_id}")
            feature = np.asarray(step.pop("feature"), dtype=np.float64)
            if feature.ndim != 1 or not np.all(np.isfinite(feature)):
                raise ValueError(f"Invalid sampled policy feature: {sample_id}")
            sample_ids.append(sample_id)
            step_indices.append(step_index)
            features.append(feature)
    if not features:
        raise ValueError("Policy sampling produced no feature states")
    matrix = np.stack(features)
    np.savez(
        path,
        sample_ids=np.asarray(sample_ids, dtype=np.str_),
        step_indices=np.asarray(step_indices, dtype=np.int32),
        features=matrix,
    )
    return {
        "feature_sidecar": path.name,
        "feature_sidecar_sha256": sha256_file(path),
        "feature_dtype": str(matrix.dtype),
        "feature_dimension": int(matrix.shape[1]),
        "feature_states": int(matrix.shape[0]),
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


if __name__ == "__main__":
    main()
