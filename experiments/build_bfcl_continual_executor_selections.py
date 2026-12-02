#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--pipelines", type=Path, required=True)
    parser.add_argument("--stage", choices=("validation", "heldout"), default="heldout")
    parser.add_argument("--model-key", default="acil_rls_no_replay")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--selection-mode",
        choices=("balanced-count", "all-seen"),
        default="balanced-count",
    )
    parser.add_argument("--per-phase", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20260718)
    args = parser.parse_args()
    if args.per_phase <= 0:
        parser.error("--per-phase must be positive")

    manifest = read_json(args.manifest)
    pipelines = read_json(args.pipelines)["generated_pipelines"]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for phase in manifest["phases"]:
        phase_index = int(phase["phase"])
        mapping = pipelines[str(phase_index)][args.model_key]
        if args.selection_mode == "all-seen":
            selection = select_all_seen_phase_conversations(
                phase, mapping, stage=args.stage
            )
        else:
            selection = select_phase_conversations(
                phase,
                mapping,
                stage=args.stage,
                count=args.per_phase,
                seed=args.seed,
            )
        selection.update(
            {
                "phase": phase_index,
                "stage": args.stage,
                "model_key": args.model_key,
                "manifest_sha256": manifest["manifest_sha256"],
                "pipelines_sha256": file_sha256(args.pipelines),
                "seed": args.seed,
                "selection_mode": args.selection_mode,
            }
        )
        output = args.output_dir / f"phase-{phase_index}.json"
        output.write_text(
            json.dumps(selection, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        outputs.append(str(output))
    print(json.dumps({"outputs": outputs}, sort_keys=True))


def select_phase_conversations(
    phase: dict[str, Any],
    pipelines: dict[str, list[str]],
    *,
    stage: str,
    count: int,
    seed: int,
) -> dict[str, Any]:
    buckets = phase["splits"][stage]
    phase_index = int(phase["phase"])
    selected: list[str] = []
    provenance: dict[str, str] = {}
    if phase_index == 0 or not buckets["old"]["conversation_ids"]:
        chosen = stable_take(
            buckets["new"]["conversation_ids"], count, seed, phase_index, "new"
        )
        selected.extend(chosen)
        provenance.update({conversation_id: "new" for conversation_id in chosen})
    else:
        old_count = count // 2
        new_count = count - old_count
        for bucket, amount in (("new", new_count), ("old", old_count)):
            chosen = stable_take(
                buckets[bucket]["conversation_ids"],
                amount,
                seed,
                phase_index,
                bucket,
            )
            selected.extend(chosen)
            provenance.update({conversation_id: bucket for conversation_id in chosen})
    if len(selected) != count or len(set(selected)) != count:
        raise ValueError("Could not build a unique phase selection")
    available_conversations = {
        sample_id.split(":turn-", 1)[0] for sample_id in pipelines
    }
    missing = set(selected) - available_conversations
    if missing:
        raise ValueError(f"Selected conversations lack pipelines: {sorted(missing)}")
    return {
        "selected_ids": sorted(selected),
        "bucket_by_conversation": dict(sorted(provenance.items())),
    }


def select_all_seen_phase_conversations(
    phase: dict[str, Any],
    pipelines: dict[str, list[str]],
    *,
    stage: str,
) -> dict[str, Any]:
    buckets = phase["splits"][stage]
    selected = list(map(str, buckets["all_seen"]["conversation_ids"]))
    new_ids = set(map(str, buckets["new"]["conversation_ids"]))
    old_ids = set(map(str, buckets["old"]["conversation_ids"]))
    if not selected or set(selected) != new_ids | old_ids or new_ids & old_ids:
        raise ValueError("All-seen selection does not partition into new and old")
    available_conversations = {
        sample_id.split(":turn-", 1)[0] for sample_id in pipelines
    }
    missing = set(selected) - available_conversations
    if missing:
        raise ValueError(f"Selected conversations lack pipelines: {sorted(missing)}")
    provenance = {
        conversation_id: "new" if conversation_id in new_ids else "old"
        for conversation_id in selected
    }
    return {
        "selected_ids": sorted(selected),
        "bucket_by_conversation": dict(sorted(provenance.items())),
    }


def stable_take(
    values: Sequence[str], count: int, seed: int, phase: int, bucket: str
) -> list[str]:
    if count < 0 or count > len(values):
        raise ValueError(f"Cannot take {count} values from {len(values)}")
    return sorted(
        map(str, values),
        key=lambda value: hashlib.sha256(
            f"{seed}:{phase}:{bucket}:{value}".encode("utf-8")
        ).hexdigest(),
    )[:count]


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    main()
