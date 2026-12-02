#!/usr/bin/env python3
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from cag.model.action_tokens import ActionTokenRegistry
from cag.model.analytic_action_head import AnalyticActionHead
from cag.model.continual_baselines import (
    OnlineEWCSoftmaxHead,
    ReservoirReplayBuffer,
    StreamingLinearHead,
    StreamingMLPHead,
    StreamingSoftmaxHead,
)
from cag.model.qwen_action_features import FrozenQwenActionFeatures
from evaluate_bfcl_continual import (
    file_sha256,
    rows_for_bucket,
    split_arrays,
    validate_inputs,
    validate_selection,
)


PROTOCOL_VERSION = 2
BASE_MODELS = (
    "frozen_p0",
    "current_only_no_replay",
    "online_sgd_no_replay",
    "bp_linear_no_replay",
    "bp_mlp_no_replay",
    "ewc_no_replay",
    "lwf_no_replay",
    "acil_rls_no_replay",
    "offline_full_stream_oracle",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature-cache", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--phase-manifest",
        type=Path,
        help=(
            "Compatible rephased schedule; the base manifest still anchors the "
            "feature cache and selected hyperparameters"
        ),
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--stage", choices=("validation", "heldout"), required=True)
    parser.add_argument("--selection-from", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--allow-model-path-relocation",
        action="store_true",
        help=(
            "Allow a transferred feature cache to use the same named local model "
            "directory at a different absolute path; the relocation and runtime "
            "config hash are recorded in the output."
        ),
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--max-actions", type=int, default=12)
    parser.add_argument("--replay-capacity", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20260717)
    parser.add_argument("--sgd-learning-rate", type=float, default=0.2)
    parser.add_argument("--sgd-epochs", type=int, default=5)
    parser.add_argument("--softmax-l2", type=float, default=0.0)
    parser.add_argument("--linear-learning-rate", type=float, default=1e-3)
    parser.add_argument("--linear-epochs", type=int, default=200)
    parser.add_argument("--linear-weight-decay", type=float, default=1e-4)
    parser.add_argument(
        "--bp-objective",
        choices=("cross_entropy", "squared_error"),
        default="cross_entropy",
    )
    parser.add_argument("--mlp-hidden-size", type=int, default=256)
    parser.add_argument("--mlp-learning-rate", type=float, default=1e-3)
    parser.add_argument("--mlp-epochs", type=int, default=50)
    parser.add_argument("--mlp-weight-decay", type=float, default=1e-4)
    parser.add_argument("--mlp-seed", type=int, default=0)
    parser.add_argument("--merge-startup-phases", action="store_true")
    parser.add_argument(
        "--shared-analytic-startup-base-phases",
        type=int,
        help=(
            "Fit the analytic Startup checkpoint once from this many leading "
            "base-manifest phases, then initialize ACIL and both BP continuation "
            "heads from that identical function. Phase-manifest updates begin "
            "after Startup."
        ),
    )
    parser.add_argument(
        "--shared-startup-checkpoint",
        type=Path,
        help=(
            "Persistent analytic Startup checkpoint shared across continuation "
            "granularities. Requires --shared-analytic-startup-base-phases."
        ),
    )
    parser.add_argument(
        "--locked-acil-startup-checkpoint",
        type=Path,
        help=(
            "Load an externally locked analytic Startup state for ACIL only. "
            "BP heads still fit their own Startup weights."
        ),
    )
    parser.add_argument(
        "--locked-acil-startup-provenance",
        type=Path,
        help="Provenance JSON paired with --locked-acil-startup-checkpoint.",
    )
    parser.add_argument(
        "--locked-acil-source-phase-manifest",
        type=Path,
        help=(
            "Original phase manifest paired with a locked ACIL Startup. When "
            "the continuation is rephased, phase 0 must remain identical."
        ),
    )
    parser.add_argument("--ewc-lambda", type=float, default=10.0)
    parser.add_argument("--ewc-fisher-decay", type=float, default=1.0)
    parser.add_argument("--lwf-alpha", type=float, default=0.5)
    parser.add_argument("--lwf-temperature", type=float, default=2.0)
    parser.add_argument("--evaluate-model", action="append")
    args = parser.parse_args()
    if (
        args.shared_startup_checkpoint is not None
        and args.shared_analytic_startup_base_phases is None
    ):
        parser.error(
            "--shared-startup-checkpoint requires "
            "--shared-analytic-startup-base-phases"
        )
    if (args.locked_acil_startup_checkpoint is None) != (
        args.locked_acil_startup_provenance is None
    ):
        parser.error(
            "--locked-acil-startup-checkpoint and "
            "--locked-acil-startup-provenance must be provided together"
        )
    if (
        args.locked_acil_startup_checkpoint is not None
        and args.shared_analytic_startup_base_phases is not None
    ):
        parser.error("Locked ACIL-only and shared Startup modes are mutually exclusive")

    contract_manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    manifest = (
        json.loads(args.phase_manifest.read_text(encoding="utf-8"))
        if args.phase_manifest is not None
        else contract_manifest
    )
    if args.phase_manifest is not None:
        validate_rephased_manifest(contract_manifest, manifest)
    cache = np.load(args.feature_cache)
    cache_sha256 = file_sha256(args.feature_cache)
    validate_inputs(cache, contract_manifest, args.stage)
    selection = json.loads(args.selection_from.read_text(encoding="utf-8"))
    validate_selection(selection, cache, contract_manifest, cache_sha256)
    model_path_contract = validate_model_contract(
        cache, args.model, allow_path_relocation=args.allow_model_path_relocation
    )
    rows = read_jsonl(args.data)
    validate_rows(rows, manifest, args.stage)

    optional_models = (
        "acil_selected",
        "acil_rls_1",
        "current_only_ridge",
        f"reservoir_replay_{args.replay_capacity}",
    )
    available_models = BASE_MODELS + optional_models
    selected_models = tuple(args.evaluate_model or BASE_MODELS)
    unknown_models = set(selected_models) - set(available_models)
    if unknown_models:
        parser.error(f"Unknown evaluate model(s): {sorted(unknown_models)}")
    ridge = float(selection["selected"]["ridge"])
    forgetting_factor = float(selection["selected"]["forgetting_factor"])
    shared_startup_head = None
    shared_startup_metadata = None
    if args.shared_analytic_startup_base_phases is not None:
        if args.shared_startup_checkpoint is None:
            shared_startup_head, shared_startup_metadata = fit_shared_startup_head(
                cache,
                contract_manifest,
                ridge=ridge,
                forgetting_factor=forgetting_factor,
                base_phase_count=args.shared_analytic_startup_base_phases,
            )
        else:
            shared_startup_head, shared_startup_metadata = (
                load_or_fit_shared_startup_head(
                    cache,
                    contract_manifest,
                    args.shared_startup_checkpoint,
                    cache_sha256=cache_sha256,
                    manifest_sha256=contract_manifest["manifest_sha256"],
                    ridge=ridge,
                    forgetting_factor=forgetting_factor,
                    base_phase_count=args.shared_analytic_startup_base_phases,
                )
            )
    startup_phase_count = int(
        manifest.get("startup_phase_count", 2 if args.merge_startup_phases else 1)
    )
    if not 1 <= startup_phase_count <= len(manifest["phases"]):
        raise ValueError("startup_phase_count must index the declared phases")
    bp_independent_startup = args.locked_acil_startup_checkpoint is not None
    if bp_independent_startup:
        shared_startup_head, shared_startup_metadata = load_locked_acil_startup_head(
            args.locked_acil_startup_checkpoint,
            args.locked_acil_startup_provenance,
            source_phase_manifest=args.locked_acil_source_phase_manifest,
            cache=cache,
            cache_sha256=cache_sha256,
            schedule=manifest,
            ridge=ridge,
            seed=args.seed,
        )
    training_cost: dict[str, Any] = {}
    pre_update_snapshots: list[dict[str, Any]] = []
    snapshots = build_head_snapshots(
        cache,
        manifest,
        ridge=ridge,
        forgetting_factor=forgetting_factor,
        replay_capacity=args.replay_capacity,
        seed=args.seed,
        sgd_learning_rate=args.sgd_learning_rate,
        sgd_epochs=args.sgd_epochs,
        softmax_l2=args.softmax_l2,
        linear_learning_rate=args.linear_learning_rate,
        linear_epochs=args.linear_epochs,
        linear_weight_decay=args.linear_weight_decay,
        bp_objective=args.bp_objective,
        mlp_hidden_size=args.mlp_hidden_size,
        mlp_learning_rate=args.mlp_learning_rate,
        mlp_epochs=args.mlp_epochs,
        mlp_weight_decay=args.mlp_weight_decay,
        mlp_seed=args.mlp_seed,
        merge_startup_phases=args.merge_startup_phases,
        startup_phase_count=startup_phase_count,
        ewc_lambda=args.ewc_lambda,
        ewc_fisher_decay=args.ewc_fisher_decay,
        lwf_alpha=args.lwf_alpha,
        lwf_temperature=args.lwf_temperature,
        training_cost=training_cost,
        pre_update_snapshots=pre_update_snapshots,
        shared_startup_head=shared_startup_head,
        bp_independent_startup=bp_independent_startup,
    )
    if shared_startup_head is not None and not bp_independent_startup:
        shared_startup_metadata["functional_prediction_sha256"] = (
            assert_shared_startup_predictions(cache, snapshots[0])
        )
    elif shared_startup_head is not None:
        assert_locked_acil_startup_state(shared_startup_head, snapshots[0])
    registry = ActionTokenRegistry.from_skills(
        sorted(manifest["tool_introduction_phase"])
    )
    extractor = FrozenQwenActionFeatures(
        args.model,
        registry,
        device=args.device,
        feature_prompt=str(cache["feature_prompt"].item()),
        feature_layer=int(cache["feature_layer"].item()),
    )
    result = evaluate_free_running(
        extractor,
        registry,
        rows,
        manifest,
        snapshots,
        selected_models,
        stage=args.stage,
        batch_size=args.batch_size,
        max_actions=args.max_actions,
        pre_update_snapshots=pre_update_snapshots,
        startup_phase_count=startup_phase_count,
    )
    result.update(
        {
            "protocol_version": PROTOCOL_VERSION,
            "stage": args.stage,
            "model": str(Path(args.model).expanduser().resolve()),
            "model_path_contract": model_path_contract,
            "feature_cache": str(args.feature_cache),
            "feature_cache_sha256": cache_sha256,
            "manifest": str(args.manifest),
            "manifest_sha256": contract_manifest["manifest_sha256"],
            "phase_manifest": (
                str(args.phase_manifest) if args.phase_manifest is not None else None
            ),
            "phase_manifest_sha256": manifest["manifest_sha256"],
            "data": str(args.data),
            "data_sha256": file_sha256(args.data),
            "selection_from": str(args.selection_from),
            "selection_sha256": file_sha256(args.selection_from),
            "ridge": ridge,
            "forgetting_factor": forgetting_factor,
            "batch_size": args.batch_size,
            "max_actions": args.max_actions,
            "replay_capacity": args.replay_capacity,
            "seed": args.seed,
            "head_hyperparameters": {
                "sgd_learning_rate": args.sgd_learning_rate,
                "sgd_epochs": args.sgd_epochs,
                "softmax_l2": args.softmax_l2,
                "linear_learning_rate": args.linear_learning_rate,
                "linear_epochs": args.linear_epochs,
                "linear_weight_decay": args.linear_weight_decay,
                "bp_objective": args.bp_objective,
                "bp_independent_startup": bp_independent_startup,
                "mlp_hidden_size": args.mlp_hidden_size,
                "mlp_learning_rate": args.mlp_learning_rate,
                "mlp_epochs": args.mlp_epochs,
                "mlp_weight_decay": args.mlp_weight_decay,
                "mlp_seed": args.mlp_seed,
                "merge_startup_phases": args.merge_startup_phases,
                "startup_phase_count": startup_phase_count,
                "ewc_lambda": args.ewc_lambda,
                "ewc_fisher_decay": args.ewc_fisher_decay,
                "lwf_alpha": args.lwf_alpha,
                "lwf_temperature": args.lwf_temperature,
            },
            "training_cost": {
                name: training_cost[name]
                for name in selected_models
            },
            "shared_startup_checkpoint": shared_startup_metadata,
            "scope": (
                "free-running ACIL planner pipelines on the adapted BFCL add-only "
                "stream; planner quality only, not executor success"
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
                "summary": result["summary"],
                "output": str(args.output),
            },
            sort_keys=True,
        )
    )


def build_head_snapshots(
    cache: Any,
    manifest: dict[str, Any],
    *,
    ridge: float,
    forgetting_factor: float,
    replay_capacity: int,
    seed: int,
    sgd_learning_rate: float = 0.2,
    sgd_epochs: int = 5,
    softmax_l2: float = 0.0,
    linear_learning_rate: float = 1e-3,
    linear_epochs: int = 200,
    linear_weight_decay: float = 1e-4,
    bp_objective: str = "cross_entropy",
    mlp_hidden_size: int = 256,
    mlp_learning_rate: float = 1e-3,
    mlp_epochs: int = 50,
    mlp_weight_decay: float = 1e-4,
    mlp_seed: int = 0,
    merge_startup_phases: bool = False,
    startup_phase_count: Optional[int] = None,
    ewc_lambda: float = 10.0,
    ewc_fisher_decay: float = 1.0,
    lwf_alpha: float = 0.5,
    lwf_temperature: float = 2.0,
    training_cost: dict[str, Any] | None = None,
    pre_update_snapshots: list[dict[str, Any]] | None = None,
    shared_startup_head: AnalyticActionHead | None = None,
    bp_independent_startup: bool = False,
) -> list[dict[str, Any]]:
    if startup_phase_count is None:
        startup_phase_count = 2 if merge_startup_phases else 1
    if not 1 <= startup_phase_count <= len(manifest["phases"]):
        raise ValueError("startup_phase_count must index the declared phases")
    train = split_arrays(cache, "train")
    dimension = train["features"].shape[1]
    action_count = train["targets"].shape[1]
    actions = tuple(map(str, cache["actions"]))
    if len(actions) != action_count:
        raise ValueError("Feature-cache actions do not match target columns")
    selected = (
        shared_startup_head.copy()
        if shared_startup_head is not None
        else AnalyticActionHead.empty(dimension, action_count, ridge=ridge)
    )
    exact = AnalyticActionHead.empty(dimension, action_count, ridge=ridge)
    online_sgd = StreamingSoftmaxHead.empty(
        dimension,
        action_count,
        learning_rate=sgd_learning_rate,
        l2=softmax_l2,
    )
    if shared_startup_head is None or bp_independent_startup:
        bp_linear = StreamingLinearHead.empty(
            dimension,
            action_count,
            learning_rate=linear_learning_rate,
            weight_decay=linear_weight_decay,
        )
        bp_mlp = StreamingMLPHead.empty(
            dimension,
            action_count,
            hidden_dimension=mlp_hidden_size,
            learning_rate=mlp_learning_rate,
            weight_decay=mlp_weight_decay,
            seed=mlp_seed,
        )
    else:
        bp_linear = StreamingLinearHead.from_prior(
            shared_startup_head.weights,
            learning_rate=linear_learning_rate,
            weight_decay=linear_weight_decay,
        )
        bp_mlp = StreamingMLPHead.from_prior(
            shared_startup_head.weights,
            hidden_dimension=mlp_hidden_size,
            learning_rate=mlp_learning_rate,
            weight_decay=mlp_weight_decay,
            seed=mlp_seed,
        )
    lwf = StreamingSoftmaxHead.empty(
        dimension,
        action_count,
        learning_rate=sgd_learning_rate,
        l2=softmax_l2,
    )
    ewc = OnlineEWCSoftmaxHead.empty(
        dimension,
        action_count,
        learning_rate=sgd_learning_rate,
        ewc_lambda=ewc_lambda,
        fisher_decay=ewc_fisher_decay,
        l2=softmax_l2,
    )
    replay = ReservoirReplayBuffer(capacity=replay_capacity, seed=seed)
    started = time.perf_counter()
    oracle = AnalyticActionHead.fit(train["features"], train["targets"], ridge=ridge)
    oracle_seconds = time.perf_counter() - started
    blank = AnalyticActionHead.empty(dimension, action_count, ridge=ridge)
    frozen: AnalyticActionHead | None = None
    current: AnalyticActionHead | None = None
    replay_head: AnalyticActionHead | None = None
    snapshots: list[dict[str, Any]] = []
    timings: dict[str, list[float]] = defaultdict(list)
    for phase in manifest["phases"]:
        pre_current = current.copy() if current is not None else blank.copy()
        pre_frozen = frozen.copy() if frozen is not None else blank.copy()
        pre_replay = replay_head.copy() if replay_head is not None else blank.copy()
        if pre_update_snapshots is not None:
            pre_update_snapshots.append(
                snapshot_mapping(
                    selected=selected.copy(),
                    exact=exact.copy(),
                    current=pre_current,
                    frozen=pre_frozen,
                    replay=pre_replay,
                    replay_capacity=replay_capacity,
                    online_sgd=online_sgd.copy(),
                    bp_linear=bp_linear.copy(),
                    bp_mlp=bp_mlp.copy(),
                    ewc=ewc.copy(),
                    lwf=lwf.copy(),
                    oracle=oracle,
                )
            )
        new_rows = rows_for_bucket(train, phase, "train", "new")
        features = train["features"][new_rows]
        targets = train["targets"][new_rows]
        phase_index = int(phase["phase"])
        bp_features = features
        bp_targets = targets
        skip_bp_update = (
            shared_startup_head is not None
            and not bp_independent_startup
            and phase_index == 0
        ) or phase_index < startup_phase_count - 1
        if phase_index == startup_phase_count - 1 and startup_phase_count > 1:
            startup_rows = np.logical_or.reduce(
                [
                    rows_for_bucket(train, item, "train", "new")
                    for item in manifest["phases"][:startup_phase_count]
                ]
            )
            bp_features = train["features"][startup_rows]
            bp_targets = train["targets"][startup_rows]

        has_new_rows = bool(features.shape[0])

        started = time.perf_counter()
        update_shared_head = has_new_rows and not (
            shared_startup_head is not None and phase_index == 0
        )
        if update_shared_head:
            selected.update_batch(
                features,
                targets,
                forgetting_factor=(1.0 if phase_index == 0 else forgetting_factor),
            )
        timings["acil_rls_no_replay"].append(
            time.perf_counter() - started if update_shared_head else 0.0
        )

        started = time.perf_counter()
        if has_new_rows:
            exact.update_batch(features, targets)
        timings["acil_rls_1"].append(time.perf_counter() - started)

        started = time.perf_counter()
        if has_new_rows:
            current = AnalyticActionHead.fit(features, targets, ridge=ridge)
        elif current is None:
            current = blank.copy()
        timings["current_only_no_replay"].append(time.perf_counter() - started)

        started = time.perf_counter()
        if has_new_rows:
            replay.add(features, targets)
            replay_features, replay_targets = replay.arrays()
            replay_head = AnalyticActionHead.fit(
                replay_features, replay_targets, ridge=ridge
            )
        elif replay_head is None:
            replay_head = blank.copy()
        timings[f"reservoir_replay_{replay_capacity}"].append(
            time.perf_counter() - started
        )

        started = time.perf_counter()
        if has_new_rows:
            online_sgd.update_epochs(features, targets, epochs=sgd_epochs)
        timings["online_sgd_no_replay"].append(time.perf_counter() - started)

        started = time.perf_counter()
        update_bp = not skip_bp_update and bool(bp_features.shape[0])
        if update_bp:
            bp_linear.update_epochs(
                bp_features,
                bp_targets,
                epochs=linear_epochs,
                objective=bp_objective,
                allowed_indices=active_action_indices(actions, manifest, phase_index),
            )
        timings["bp_linear_no_replay"].append(
            time.perf_counter() - started if update_bp else 0.0
        )

        started = time.perf_counter()
        if update_bp:
            bp_mlp.update_epochs(
                bp_features,
                bp_targets,
                epochs=mlp_epochs,
                objective=bp_objective,
                allowed_indices=active_action_indices(actions, manifest, phase_index),
            )
        timings["bp_mlp_no_replay"].append(
            time.perf_counter() - started if update_bp else 0.0
        )

        started = time.perf_counter()
        if has_new_rows:
            ewc.update_phase(features, targets, epochs=sgd_epochs)
        timings["ewc_no_replay"].append(time.perf_counter() - started)

        started = time.perf_counter()
        if not has_new_rows:
            pass
        elif phase_index == 0:
            lwf.update_epochs(features, targets, epochs=sgd_epochs)
        else:
            preserved = tuple(
                index
                for index, action in enumerate(actions)
                if action not in manifest["tool_introduction_phase"]
                or int(manifest["tool_introduction_phase"][action]) < phase_index
            )
            lwf.update_distilled(
                features,
                targets,
                teacher_weights=lwf.weights.copy(),
                preserve_indices=preserved,
                alpha=lwf_alpha,
                temperature=lwf_temperature,
                epochs=sgd_epochs,
            )
        timings["lwf_no_replay"].append(time.perf_counter() - started)

        if frozen is None:
            frozen = current.copy()
        timings["frozen_p0"].append(
            timings["current_only_no_replay"][-1] if phase_index == 0 else 0.0
        )
        snapshots.append(
            snapshot_mapping(
                selected=selected.copy(),
                exact=exact.copy(),
                current=current,
                frozen=frozen,
                replay=replay_head,
                replay_capacity=replay_capacity,
                online_sgd=online_sgd.copy(),
                bp_linear=bp_linear.copy(),
                bp_mlp=bp_mlp.copy(),
                ewc=ewc.copy(),
                lwf=lwf.copy(),
                oracle=oracle,
            )
        )

    if training_cost is not None:
        training_cost.clear()
        final_heads = snapshots[-1]
        for model_name in set(final_heads) - {"offline_full_stream_oracle"}:
            canonical = {
                "acil_selected": "acil_rls_no_replay",
                "current_only_ridge": "current_only_no_replay",
            }.get(model_name, model_name)
            phase_seconds = timings[canonical]
            raw_replay_bytes = (
                replay.state_bytes if model_name.startswith("reservoir_replay_") else 0
            )
            training_cost[model_name] = head_cost_record(
                phase_seconds,
                final_heads[model_name],
                raw_replay_bytes=raw_replay_bytes,
            )
        training_cost["offline_full_stream_oracle"] = head_cost_record(
            [], oracle, offline_fit_seconds=oracle_seconds, future_data=True
        )
    return snapshots


def fit_shared_startup_head(
    cache: Any,
    contract_manifest: dict[str, Any],
    *,
    ridge: float,
    forgetting_factor: float,
    base_phase_count: int,
) -> tuple[AnalyticActionHead, dict[str, Any]]:
    phases = list(contract_manifest["phases"])
    if not 1 <= base_phase_count < len(phases):
        raise ValueError(
            "shared Startup must contain at least one phase and leave an increment"
        )
    train = split_arrays(cache, "train")
    head = AnalyticActionHead.empty(
        train["features"].shape[1], train["targets"].shape[1], ridge=ridge
    )
    row_counts = []
    for offset, phase in enumerate(phases[:base_phase_count]):
        mask = rows_for_bucket(train, phase, "train", "new")
        features = train["features"][mask]
        targets = train["targets"][mask]
        row_counts.append(int(features.shape[0]))
        if features.shape[0]:
            head.update_batch(
                features,
                targets,
                forgetting_factor=(1.0 if offset == 0 else forgetting_factor),
            )
    return head, {
        "protocol": "shared-analytic-startup-continuation-v1",
        "base_phase_count": base_phase_count,
        "base_phase_ids": [int(phase["phase"]) for phase in phases[:base_phase_count]],
        "base_phase_training_rows": row_counts,
        "head_state_sha256": head_state_sha256(head),
        "startup_retrained_per_branch": False,
        "continuation_only_after_startup": True,
    }


def load_or_fit_shared_startup_head(
    cache: Any,
    contract_manifest: dict[str, Any],
    checkpoint_path: Path,
    *,
    cache_sha256: str,
    manifest_sha256: str,
    ridge: float,
    forgetting_factor: float,
    base_phase_count: int,
) -> tuple[AnalyticActionHead, dict[str, Any]]:
    checkpoint_path = checkpoint_path.expanduser().resolve()
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = checkpoint_path.with_suffix(checkpoint_path.suffix + ".lock")
    with lock_path.open("a+", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if checkpoint_path.exists():
            head, metadata = load_shared_startup_head(
                checkpoint_path,
                cache_sha256=cache_sha256,
                manifest_sha256=manifest_sha256,
                ridge=ridge,
                forgetting_factor=forgetting_factor,
                base_phase_count=base_phase_count,
            )
        else:
            head, metadata = fit_shared_startup_head(
                cache,
                contract_manifest,
                ridge=ridge,
                forgetting_factor=forgetting_factor,
                base_phase_count=base_phase_count,
            )
            metadata.update(
                {
                    "feature_cache_sha256": cache_sha256,
                    "manifest_sha256": manifest_sha256,
                    "ridge": ridge,
                    "forgetting_factor": forgetting_factor,
                }
            )
            temporary = checkpoint_path.with_name(
                f".{checkpoint_path.name}.{os.getpid()}.tmp"
            )
            try:
                with temporary.open("wb") as handle:
                    np.savez_compressed(
                        handle,
                        weights=np.ascontiguousarray(head.weights),
                        precision=np.ascontiguousarray(head.precision),
                        metadata_json=np.asarray(
                            json.dumps(metadata, sort_keys=True)
                        ),
                    )
                os.replace(temporary, checkpoint_path)
            finally:
                temporary.unlink(missing_ok=True)
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    metadata = dict(metadata)
    metadata.update(
        {
            "checkpoint_path": str(checkpoint_path),
            "checkpoint_sha256": file_sha256(checkpoint_path),
            "loaded_from_persisted_checkpoint": True,
        }
    )
    return head, metadata


def load_shared_startup_head(
    checkpoint_path: Path,
    *,
    cache_sha256: str,
    manifest_sha256: str,
    ridge: float,
    forgetting_factor: float,
    base_phase_count: int,
) -> tuple[AnalyticActionHead, dict[str, Any]]:
    with np.load(checkpoint_path, allow_pickle=False) as payload:
        weights = np.asarray(payload["weights"], dtype=np.float64)
        precision = np.asarray(payload["precision"], dtype=np.float64)
        metadata = json.loads(str(payload["metadata_json"].item()))
    expected = {
        "protocol": "shared-analytic-startup-continuation-v1",
        "feature_cache_sha256": cache_sha256,
        "manifest_sha256": manifest_sha256,
        "ridge": ridge,
        "forgetting_factor": forgetting_factor,
        "base_phase_count": base_phase_count,
    }
    mismatches = {
        key: {"expected": value, "actual": metadata.get(key)}
        for key, value in expected.items()
        if metadata.get(key) != value
    }
    if mismatches:
        raise ValueError(
            f"Shared Startup checkpoint contract mismatch: {mismatches}"
        )
    if weights.ndim != 2 or precision.shape != (weights.shape[0], weights.shape[0]):
        raise ValueError("Shared Startup checkpoint arrays have invalid shapes")
    head = AnalyticActionHead(weights=weights, precision=precision, ridge=ridge)
    actual_state_sha256 = head_state_sha256(head)
    if metadata.get("head_state_sha256") != actual_state_sha256:
        raise ValueError("Shared Startup checkpoint state hash mismatch")
    return head, metadata


def load_locked_acil_startup_head(
    checkpoint_path: Path,
    provenance_path: Path,
    *,
    source_phase_manifest: Path | None,
    cache: Any,
    cache_sha256: str,
    schedule: dict[str, Any],
    ridge: float,
    seed: int,
) -> tuple[AnalyticActionHead, dict[str, Any]]:
    checkpoint_path = checkpoint_path.expanduser().resolve()
    provenance_path = provenance_path.expanduser().resolve()
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    expected = {
        "seed": seed,
        "checkpoint_phase": 0,
    }
    mismatches = {
        key: {"expected": value, "actual": provenance.get(key)}
        for key, value in expected.items()
        if provenance.get(key) != value
    }
    contracts = provenance.get("contracts", {})
    contract_expected = {"feature_cache_sha256": cache_sha256}
    mismatches.update(
        {
            f"contracts.{key}": {"expected": value, "actual": contracts.get(key)}
            for key, value in contract_expected.items()
            if contracts.get(key) != value
        }
    )
    source_schedule = schedule
    continuation_rephased = (
        contracts.get("phase_manifest_sha256") != schedule["manifest_sha256"]
    )
    if continuation_rephased:
        if source_phase_manifest is None:
            mismatches["contracts.phase_manifest_sha256"] = {
                "expected": schedule["manifest_sha256"],
                "actual": contracts.get("phase_manifest_sha256"),
            }
        else:
            source_schedule = json.loads(
                source_phase_manifest.read_text(encoding="utf-8")
            )
            if (
                source_schedule.get("manifest_sha256")
                != contracts.get("phase_manifest_sha256")
            ):
                mismatches["source_phase_manifest.manifest_sha256"] = {
                    "expected": contracts.get("phase_manifest_sha256"),
                    "actual": source_schedule.get("manifest_sha256"),
                }
            if source_schedule.get("startup_phase_count") != schedule.get(
                "startup_phase_count"
            ):
                mismatches["startup_phase_count"] = {
                    "expected": source_schedule.get("startup_phase_count"),
                    "actual": schedule.get("startup_phase_count"),
                }
            if source_schedule["phases"][0] != schedule["phases"][0]:
                mismatches["startup_phase"] = {
                    "expected": "identical to locked source phase 0",
                    "actual": "different phase 0",
                }
    checkpoint_sha256 = file_sha256(checkpoint_path)
    if provenance.get("checkpoint_sha256") != checkpoint_sha256:
        mismatches["checkpoint_sha256"] = {
            "expected": provenance.get("checkpoint_sha256"),
            "actual": checkpoint_sha256,
        }
    if mismatches:
        raise ValueError(f"Locked ACIL Startup contract mismatch: {mismatches}")
    with np.load(checkpoint_path, allow_pickle=False) as payload:
        weights = np.asarray(payload["weights"], dtype=np.float64)
        precision = np.asarray(payload["precision"], dtype=np.float64)
        checkpoint_ridge = float(payload["ridge"].item())
        checkpoint_seed = int(payload["seed"].item())
        checkpoint_phase = int(payload["phase"].item())
        checkpoint_actions = tuple(map(str, payload["actions"]))
    train = split_arrays(cache, "train")
    expected_shape = (train["features"].shape[1], train["targets"].shape[1])
    if weights.shape != expected_shape:
        raise ValueError("Locked ACIL Startup weights do not match the feature cache")
    if precision.shape != (expected_shape[0], expected_shape[0]):
        raise ValueError("Locked ACIL Startup precision has the wrong shape")
    if checkpoint_actions != tuple(map(str, cache["actions"])):
        raise ValueError("Locked ACIL Startup actions do not match the feature cache")
    if checkpoint_seed != seed or checkpoint_phase != 0:
        raise ValueError("Locked ACIL Startup seed or phase does not match")
    if not np.isclose(checkpoint_ridge, ridge, rtol=0.0, atol=0.0):
        raise ValueError("Locked ACIL Startup ridge does not match selection")
    head = AnalyticActionHead(weights=weights, precision=precision, ridge=ridge)
    return head, {
        "protocol": "locked-acil-startup-bp-independent-v1",
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": checkpoint_sha256,
        "provenance_path": str(provenance_path),
        "provenance_sha256": file_sha256(provenance_path),
        "source_head_state_sha256": provenance.get("head_state_sha256"),
        "bp_independent_startup": True,
        "startup_retrained_for_acil": False,
        "startup_retrained_for_bp": True,
        "continuation_rephased": continuation_rephased,
        "source_phase_manifest": (
            str(source_phase_manifest.expanduser().resolve())
            if source_phase_manifest is not None
            else None
        ),
        "source_phase_manifest_sha256": source_schedule.get("manifest_sha256"),
        "continuation_phase_manifest_sha256": schedule.get("manifest_sha256"),
    }


def head_state_sha256(head: AnalyticActionHead) -> str:
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(head.weights).tobytes())
    digest.update(np.ascontiguousarray(head.precision).tobytes())
    return digest.hexdigest()


def assert_locked_acil_startup_state(
    locked_head: AnalyticActionHead, startup_snapshot: dict[str, Any]
) -> None:
    startup_head = startup_snapshot["acil_rls_no_replay"]
    if not np.array_equal(locked_head.weights, startup_head.weights):
        raise ValueError("ACIL Startup weights changed after loading the lock")
    if not np.array_equal(locked_head.precision, startup_head.precision):
        raise ValueError("ACIL Startup precision changed after loading the lock")


def active_action_indices(
    actions: Sequence[str], manifest: dict[str, Any], phase_index: int
) -> tuple[int, ...]:
    introduction = manifest["tool_introduction_phase"]
    return tuple(
        index
        for index, action in enumerate(actions)
        if action not in introduction or int(introduction[action]) <= phase_index
    )


def assert_shared_startup_predictions(
    cache: Any, startup_snapshot: dict[str, Any]
) -> str:
    features = split_arrays(cache, "train")["features"]
    names = (
        "acil_rls_no_replay",
        "bp_linear_no_replay",
        "bp_mlp_no_replay",
    )
    reference = startup_snapshot[names[0]].scores(features)
    for name in names[1:]:
        candidate = startup_snapshot[name].scores(features)
        if not np.array_equal(reference, candidate):
            maximum_error = float(np.max(np.abs(reference - candidate)))
            raise AssertionError(
                f"{name} does not share the Startup prediction function; "
                f"max_abs_error={maximum_error}"
            )
    return hashlib.sha256(np.ascontiguousarray(reference).tobytes()).hexdigest()


def snapshot_mapping(
    *,
    selected: AnalyticActionHead,
    exact: AnalyticActionHead,
    current: AnalyticActionHead,
    frozen: AnalyticActionHead,
    replay: AnalyticActionHead,
    replay_capacity: int,
    online_sgd: StreamingSoftmaxHead,
    bp_linear: StreamingLinearHead,
    bp_mlp: StreamingMLPHead,
    ewc: OnlineEWCSoftmaxHead,
    lwf: StreamingSoftmaxHead,
    oracle: AnalyticActionHead,
) -> dict[str, Any]:
    return {
        "acil_rls_no_replay": selected,
        "acil_selected": selected,
        "acil_rls_1": exact,
        "current_only_no_replay": current,
        "current_only_ridge": current,
        f"reservoir_replay_{replay_capacity}": replay,
        "online_sgd_no_replay": online_sgd,
        "bp_linear_no_replay": bp_linear,
        "bp_mlp_no_replay": bp_mlp,
        "ewc_no_replay": ewc,
        "lwf_no_replay": lwf,
        "frozen_p0": frozen,
        "offline_full_stream_oracle": oracle,
    }


def head_cost_record(
    phase_seconds: Sequence[float],
    head: Any,
    *,
    raw_replay_bytes: int = 0,
    offline_fit_seconds: float = 0.0,
    future_data: bool = False,
) -> dict[str, Any]:
    update_seconds = float(sum(phase_seconds) + offline_fit_seconds)
    return {
        "phase_update_seconds": list(map(float, phase_seconds)),
        "offline_fit_seconds": float(offline_fit_seconds),
        "update_seconds": update_seconds,
        "training_seconds_excluding_model_load": update_seconds,
        "gpu_hours": 0.0,
        "state_bytes": head_state_bytes(head) + int(raw_replay_bytes),
        "raw_replay_bytes": int(raw_replay_bytes),
        "model_load_included": False,
        "evaluation_included": False,
        "uses_future_training_data": future_data,
    }


def head_state_bytes(head: Any) -> int:
    if hasattr(head, "state_bytes"):
        return int(head.state_bytes)
    arrays = [head.weights]
    if hasattr(head, "precision"):
        arrays.append(head.precision)
    return int(sum(array.nbytes for array in arrays))


def evaluate_free_running(
    extractor: FrozenQwenActionFeatures,
    registry: ActionTokenRegistry,
    rows: list[dict[str, Any]],
    manifest: dict[str, Any],
    snapshots: list[dict[str, Any]],
    model_names: Sequence[str],
    *,
    stage: str,
    batch_size: int,
    max_actions: int,
    pre_update_snapshots: list[dict[str, Any]] | None = None,
    startup_phase_count: int = 1,
) -> dict[str, Any]:
    if pre_update_snapshots is not None and len(pre_update_snapshots) != len(snapshots):
        raise ValueError("Pre-update and post-update snapshots must align")
    rows_by_id = {str(row["sample_id"]): row for row in rows}
    generated: dict[str, dict[str, dict[str, list[str]]]] = {}
    phase_results = []
    cohort_history: dict[str, dict[int, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    generation_seconds: dict[str, float] = defaultdict(float)
    forward_generation_seconds: dict[str, float] = defaultdict(float)
    forward_transfer_history: dict[str, list[float]] = defaultdict(list)
    for phase, heads in zip(manifest["phases"], snapshots, strict=True):
        phase_index = int(phase["phase"])
        sample_ids = phase["splits"][stage]["all_seen"]["sample_ids"]
        phase_rows = [rows_by_id[sample_id] for sample_id in sample_ids]
        allowed = [
            registry.active_action_indices(
                available_tool_names(row) & set(phase["active_tools"])
            )
            for row in phase_rows
        ]
        phase_generated: dict[str, dict[str, list[str]]] = {}
        model_metrics = {}
        for model_name in model_names:
            started = time.perf_counter()
            pipelines = extractor.generate_batch(
                [str(row["task_text"]) for row in phase_rows],
                heads[model_name],
                max_actions=max_actions,
                allowed_indices=allowed,
                batch_size=batch_size,
            )
            generation_seconds[model_name] += time.perf_counter() - started
            mapping = {
                str(row["sample_id"]): pipeline
                for row, pipeline in zip(phase_rows, pipelines, strict=True)
            }
            phase_generated[model_name] = mapping
            buckets = {}
            for bucket in ("all_seen", "new", "old", "composition"):
                bucket_ids = phase["splits"][stage][bucket]["sample_ids"]
                buckets[bucket] = pipeline_metrics(
                    [rows_by_id[sample_id] for sample_id in bucket_ids],
                    mapping,
                    active_tools=set(phase["active_tools"]),
                    max_actions=max_actions,
                )
            model_metrics[model_name] = buckets
            if pre_update_snapshots is not None and phase_index > 0:
                new_ids = phase["splits"][stage]["new"]["sample_ids"]
                new_rows = [rows_by_id[sample_id] for sample_id in new_ids]
                if new_rows:
                    new_allowed = [
                        registry.active_action_indices(
                            available_tool_names(row) & set(phase["active_tools"])
                        )
                        for row in new_rows
                    ]
                    started = time.perf_counter()
                    pre_pipelines = extractor.generate_batch(
                        [str(row["task_text"]) for row in new_rows],
                        pre_update_snapshots[phase_index][model_name],
                        max_actions=max_actions,
                        allowed_indices=new_allowed,
                        batch_size=batch_size,
                    )
                    forward_generation_seconds[model_name] += (
                        time.perf_counter() - started
                    )
                    pre_mapping = {
                        str(row["sample_id"]): pipeline
                        for row, pipeline in zip(new_rows, pre_pipelines, strict=True)
                    }
                    forward_transfer_history[model_name].append(
                        pipeline_metrics(
                            new_rows,
                            pre_mapping,
                            active_tools=set(phase["active_tools"]),
                            max_actions=max_actions,
                        )["pipeline_exact"]
                    )
            for cohort in range(phase_index + 1):
                cohort_ids = manifest["phases"][cohort]["splits"][stage]["new"][
                    "sample_ids"
                ]
                if cohort_ids:
                    cohort_metric = pipeline_metrics(
                        [rows_by_id[sample_id] for sample_id in cohort_ids],
                        mapping,
                        active_tools=set(phase["active_tools"]),
                        max_actions=max_actions,
                    )
                    cohort_history[model_name][cohort].append(
                        cohort_metric["pipeline_exact"]
                    )
        generated[str(phase_index)] = phase_generated
        phase_results.append(
            {
                "phase": phase_index,
                "active_tools": len(phase["active_tools"]),
                "new_tools": len(phase["new_tools"]),
                "records": len(phase_rows),
                "models": model_metrics,
            }
        )

    summary = {}
    startup_end = startup_phase_count - 1
    startup_ids = [
        sample_id
        for phase in manifest["phases"][:startup_phase_count]
        for sample_id in phase["splits"][stage]["new"]["sample_ids"]
    ]
    startup_rows = [rows_by_id[sample_id] for sample_id in startup_ids]
    for model_name in model_names:
        all_seen = [phase["models"][model_name]["all_seen"] for phase in phase_results]
        new = [phase["models"][model_name]["new"] for phase in phase_results]
        old = [phase["models"][model_name]["old"] for phase in phase_results]
        phase_exact = [float(metrics["pipeline_exact"]) for metrics in all_seen]
        reported_phase_exact = phase_exact[startup_end:]
        startup_curve = []
        for phase_index in range(startup_end, len(manifest["phases"])):
            phase = manifest["phases"][phase_index]
            startup_curve.append(
                pipeline_metrics(
                    startup_rows,
                    generated[str(phase_index)][model_name],
                    active_tools=set(phase["active_tools"]),
                    max_actions=max_actions,
                )["pipeline_exact"]
            )
        summary[model_name] = {
            "phase_pipeline_exact": phase_exact,
            "reported_checkpoint_pipeline_exact": reported_phase_exact,
            "reported_checkpoint_names": ["startup"]
            + [
                f"increment_{index}"
                for index in range(1, len(reported_phase_exact))
            ],
            "startup_cohort_pipeline_exact": startup_curve,
            "startup_to_final_drop": startup_curve[0] - startup_curve[-1],
            "startup_peak_forgetting": max(startup_curve) - startup_curve[-1],
            "reported_mean_all_seen_pipeline_exact": float(
                np.mean(reported_phase_exact)
            ),
            "reported_area_under_learning_curve": normalized_auc(
                reported_phase_exact
            ),
            "reported_tool_normalized_area_under_learning_curve": (
                normalized_auc_over_axis(
                    reported_phase_exact,
                    [
                        len(phase["active_tools"])
                        for phase in manifest["phases"][startup_end:]
                    ],
                )
            ),
            "mean_all_seen_pipeline_exact": mean_key(all_seen, "pipeline_exact"),
            "mean_all_seen_lcs_f1": mean_key(all_seen, "best_valid_lcs_f1"),
            "mean_all_seen_tool_f1": mean_key(all_seen, "best_valid_tool_f1"),
            "final_pipeline_exact": all_seen[-1]["pipeline_exact"],
            "final_lcs_f1": all_seen[-1]["best_valid_lcs_f1"],
            "final_tool_f1": all_seen[-1]["best_valid_tool_f1"],
            "final_no_end_rate": all_seen[-1]["no_end_rate"],
            "future_or_unavailable_action_rate": all_seen[-1][
                "future_or_unavailable_action_rate"
            ],
            "average_forgetting": history_metric(
                cohort_history[model_name], "forgetting"
            ),
            "backward_transfer": history_metric(cohort_history[model_name], "bwt"),
            "area_under_learning_curve": normalized_auc(phase_exact),
            "forward_transfer": mean_values(forward_transfer_history[model_name]),
            "old_task_retention": mean_key(old, "pipeline_exact"),
            "new_task_plasticity": mean_key(new, "pipeline_exact"),
            "generation_seconds": generation_seconds[model_name],
            "forward_metric_generation_seconds": forward_generation_seconds[
                model_name
            ],
        }
        summary[model_name].update(
            {
                f"phase_{index}_pipeline_exact": value
                for index, value in enumerate(phase_exact)
            }
        )
    return {
        "phases": phase_results,
        "summary": summary,
        "generated_pipelines": generated,
    }


def pipeline_metrics(
    rows: Sequence[dict[str, Any]],
    generated: dict[str, list[str]],
    *,
    active_tools: set[str],
    max_actions: int,
) -> dict[str, Any]:
    if not rows:
        return empty_pipeline_metrics()
    exact = 0
    canonical_exact = 0
    lcs_f1 = []
    tool_f1 = []
    lengths = []
    no_end = 0
    invalid_actions = 0
    generated_actions = 0
    for row in rows:
        sample_id = str(row["sample_id"])
        prediction = list(generated[sample_id])
        valid = [list(map(str, pipeline)) for pipeline in row.get(
            "valid_pipelines", [row["pipeline"]]
        )]
        exact += prediction in valid
        canonical_exact += prediction == list(map(str, row["pipeline"]))
        lcs_f1.append(max(sequence_f1(prediction, target) for target in valid))
        tool_f1.append(max(set_f1(prediction, target) for target in valid))
        lengths.append(len(prediction))
        no_end += len(prediction) >= max_actions
        allowed = available_tool_names(row) & active_tools
        invalid_actions += sum(action not in allowed for action in prediction)
        generated_actions += len(prediction)
    return {
        "records": len(rows),
        "pipeline_exact": exact / len(rows),
        "canonical_pipeline_exact": canonical_exact / len(rows),
        "best_valid_lcs_f1": float(np.mean(lcs_f1)),
        "best_valid_tool_f1": float(np.mean(tool_f1)),
        "mean_pipeline_length": float(np.mean(lengths)),
        "no_end_rate": no_end / len(rows),
        "future_or_unavailable_action_rate": (
            invalid_actions / generated_actions if generated_actions else 0.0
        ),
    }


def empty_pipeline_metrics() -> dict[str, Any]:
    return {
        "records": 0,
        "pipeline_exact": 0.0,
        "canonical_pipeline_exact": 0.0,
        "best_valid_lcs_f1": 0.0,
        "best_valid_tool_f1": 0.0,
        "mean_pipeline_length": 0.0,
        "no_end_rate": 0.0,
        "future_or_unavailable_action_rate": 0.0,
    }


def sequence_f1(prediction: Sequence[str], target: Sequence[str]) -> float:
    if not prediction and not target:
        return 1.0
    lcs = longest_common_subsequence_length(prediction, target)
    if not lcs:
        return 0.0
    precision = lcs / len(prediction)
    recall = lcs / len(target)
    return 2.0 * precision * recall / (precision + recall)


def set_f1(prediction: Sequence[str], target: Sequence[str]) -> float:
    predicted = set(prediction)
    expected = set(target)
    if not predicted and not expected:
        return 1.0
    overlap = len(predicted & expected)
    if not overlap:
        return 0.0
    precision = overlap / len(predicted)
    recall = overlap / len(expected)
    return 2.0 * precision * recall / (precision + recall)


def longest_common_subsequence_length(
    left: Sequence[str], right: Sequence[str]
) -> int:
    previous = [0] * (len(right) + 1)
    for left_item in left:
        current = [0]
        for index, right_item in enumerate(right, 1):
            if left_item == right_item:
                current.append(previous[index - 1] + 1)
            else:
                current.append(max(previous[index], current[-1]))
        previous = current
    return previous[-1]


def available_tool_names(row: dict[str, Any]) -> set[str]:
    return {
        str(tool["name"] if isinstance(tool, dict) else tool)
        for tool in row["available_tools"]
    }


def validate_model_contract(
    cache: Any, model: str, *, allow_path_relocation: bool = False
) -> dict[str, Any]:
    expected = str(Path(model).expanduser().resolve())
    actual = str(cache["model"].item())
    if actual == expected:
        return {
            "cache_model_path": actual,
            "runtime_model_path": expected,
            "path_relocated": False,
        }
    if not allow_path_relocation:
        raise ValueError(f"Feature model mismatch: cache={actual}, requested={expected}")
    if Path(actual).name != Path(expected).name:
        raise ValueError(
            "Relocated feature model directory names differ: "
            f"cache={Path(actual).name}, requested={Path(expected).name}"
        )
    config = Path(expected) / "config.json"
    if not config.is_file():
        raise FileNotFoundError(f"Relocated runtime model lacks config.json: {expected}")
    return {
        "cache_model_path": actual,
        "runtime_model_path": expected,
        "path_relocated": True,
        "runtime_config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
        "relocation_rule": "identical model directory basename plus runtime config hash",
    }


def validate_rephased_manifest(
    base: dict[str, Any], refined: dict[str, Any]
) -> None:
    if refined.get("base_manifest_sha256") != base.get("manifest_sha256"):
        raise ValueError("Rephased manifest does not bind the supplied base manifest")
    base_tools = set(map(str, base["tool_introduction_phase"]))
    refined_tools = set(map(str, refined["tool_introduction_phase"]))
    if refined_tools != base_tools:
        raise ValueError("Rephased manifest changes the tool registry")
    for split in ("train", "validation", "heldout"):
        base_source = base["sources"][split]
        refined_source = refined["sources"][split]
        if (
            refined_source.get("sha256") != base_source.get("sha256")
            or refined_source.get("records") != base_source.get("records")
        ):
            raise ValueError(f"Rephased manifest changes the {split} source")
        base_samples = {
            str(sample_id)
            for item in base["conversation_release"][split].values()
            for sample_id in item["sample_ids"]
        }
        refined_samples = {
            str(sample_id)
            for item in refined["conversation_release"][split].values()
            for sample_id in item["sample_ids"]
        }
        if refined_samples != base_samples:
            raise ValueError(f"Rephased manifest changes the {split} sample pool")


def validate_rows(
    rows: Sequence[dict[str, Any]], manifest: dict[str, Any], stage: str
) -> None:
    actual = {str(row["sample_id"]) for row in rows}
    expected = set(
        manifest["phases"][-1]["splits"][stage]["all_seen"]["sample_ids"]
    )
    if actual != expected:
        raise ValueError(
            f"{stage} rows do not match manifest: missing={sorted(expected - actual)}, "
            f"extra={sorted(actual - expected)}"
        )


def mean_key(rows: Sequence[dict[str, Any]], key: str) -> float:
    nonempty = [row[key] for row in rows if row["records"]]
    return float(np.mean(nonempty)) if nonempty else 0.0


def mean_values(values: Sequence[float]) -> float:
    return float(np.mean(values)) if values else 0.0


def normalized_auc(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return float(values[0])
    return float(
        (0.5 * values[0] + sum(values[1:-1]) + 0.5 * values[-1])
        / (len(values) - 1)
    )


def normalized_auc_over_axis(
    values: Sequence[float], positions: Sequence[float]
) -> float:
    if len(values) != len(positions):
        raise ValueError("AUC values and positions must align")
    if not values:
        return 0.0
    if len(values) == 1:
        return float(values[0])
    width = float(positions[-1] - positions[0])
    if width <= 0.0:
        raise ValueError("AUC positions must be strictly increasing overall")
    area = sum(
        0.5 * (float(left) + float(right)) * (float(x_right) - float(x_left))
        for left, right, x_left, x_right in zip(
            values[:-1], values[1:], positions[:-1], positions[1:]
        )
    )
    return float(area / width)


def history_metric(history: dict[int, list[float]], kind: str) -> float:
    values = [items for items in history.values() if items]
    if not values:
        return 0.0
    if kind == "forgetting":
        return float(np.mean([max(items) - items[-1] for items in values]))
    if kind == "bwt":
        return float(np.mean([items[-1] - items[0] for items in values]))
    raise ValueError(f"Unknown history metric: {kind}")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


if __name__ == "__main__":
    main()
