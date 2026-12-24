#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence


PROTOCOL_VERSION = 3


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--heldout", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phases", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20260717)
    args = parser.parse_args()

    sources = {
        "train": args.train,
        "validation": args.validation,
        "heldout": args.heldout,
    }
    records = {split: load_jsonl(path) for split, path in sources.items()}
    manifest = build_manifest(records, sources, phase_count=args.phases, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, sort_keys=True))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        record = json.loads(line)
        for field in ("conversation_id", "sample_id", "pipeline", "available_tools"):
            if field not in record:
                raise ValueError(f"{path}:{line_number} is missing {field}")
        if not isinstance(record["pipeline"], list):
            raise ValueError(f"{path}:{line_number} pipeline must be a list")
        records.append(record)
    if not records:
        raise ValueError(f"{path} has no records")
    return records


def build_manifest(
    records: dict[str, list[dict[str, Any]]],
    sources: dict[str, Path],
    *,
    phase_count: int,
    seed: int,
) -> dict[str, Any]:
    if phase_count <= 0:
        raise ValueError("phase_count must be positive")
    if set(records) != {"train", "validation", "heldout"}:
        raise ValueError("Expected train, validation, and heldout records")
    conversations = {
        split: index_conversations(rows) for split, rows in records.items()
    }
    _validate_split_disjointness(conversations)

    train_catalog = sorted(
        {
            tool
            for record in records["train"]
            for tool in available_tool_names(record)
        }
    )
    if not train_catalog:
        raise ValueError("Train split has no available tools")
    introduction = build_coverage_balanced_tool_schedule(
        train_catalog,
        conversations["train"],
        phase_count,
        seed,
    )
    required = {
        tool
        for split in records.values()
        for record in split
        for tool in record["pipeline"]
    }
    unseen_required = required - set(introduction)
    if unseen_required:
        raise ValueError(
            "Evaluation requires tools absent from the train catalog: "
            f"{sorted(unseen_required)}"
        )

    indexed = {
        split: annotate_conversations(grouped, introduction)
        for split, grouped in conversations.items()
    }
    phases = []
    for phase in range(phase_count):
        phases.append(
            {
                "phase": phase,
                "new_tools": sorted(
                    tool for tool, introduced in introduction.items() if introduced == phase
                ),
                "active_tools": sorted(
                    tool for tool, introduced in introduction.items() if introduced <= phase
                ),
                "splits": {
                    split: phase_buckets(items, phase)
                    for split, items in indexed.items()
                },
            }
        )

    manifest: dict[str, Any] = {
        "protocol_version": PROTOCOL_VERSION,
        "scope": "ACIL-specific add-only stream derived from adapted BFCL records",
        "official_bfcl_leaderboard_protocol": False,
        "phase_count": phase_count,
        "seed": seed,
        "schedule_rule": (
            "training conversations only: greedily add the missing tool set with "
            "the largest newly-released-conversations-per-tool ratio until each "
            "cumulative task target is reached, then add tools with minimum immediate "
            "release impact until the cumulative tool target is reached; SHA256 "
            "breaks ties; the final phase activates remaining train-catalog tools"
        ),
        "sources": {
            split: {
                "path": str(path),
                "sha256": file_sha256(path),
                "records": len(records[split]),
                "conversations": len(conversations[split]),
            }
            for split, path in sources.items()
        },
        "tool_introduction_phase": dict(sorted(introduction.items())),
        "tool_schedule_sha256": object_sha256(introduction),
        "conversation_release": {
            split: {
                conversation_id: {
                    "release_phase": item["release_phase"],
                    "required_tools": item["required_tools"],
                    "composition": item["composition"],
                    "sample_ids": item["sample_ids"],
                }
                for conversation_id, item in sorted(items.items())
            }
            for split, items in indexed.items()
        },
        "phases": phases,
        "boundary": (
            "This stream tests natural tool addition and composition. It does not "
            "supply executable semantic-version or retirement events; those remain "
            "the role of the controlled lifecycle environment."
        ),
    }
    manifest["manifest_sha256"] = object_sha256(manifest)
    return manifest


def build_tool_schedule(
    tools: Sequence[str], phase_count: int, seed: int
) -> dict[str, int]:
    unique = sorted(set(tools))
    if not unique or phase_count <= 0:
        raise ValueError("Tools and phase_count must be non-empty and positive")
    ordered = sorted(
        unique,
        key=lambda tool: (hashlib.sha256(f"{seed}:{tool}".encode()).hexdigest(), tool),
    )
    return {
        tool: min(index * phase_count // len(ordered), phase_count - 1)
        for index, tool in enumerate(ordered)
    }


def build_coverage_balanced_tool_schedule(
    tools: Sequence[str],
    train_conversations: dict[str, list[dict[str, Any]]],
    phase_count: int,
    seed: int,
) -> dict[str, int]:
    """Build a train-only curriculum with approximately even task releases."""
    catalog = set(tools)
    if not catalog or phase_count <= 0 or not train_conversations:
        raise ValueError("Tools, conversations, and phase_count must be non-empty")
    required = {
        conversation_id: {
            tool for row in rows for tool in map(str, row["pipeline"])
        }
        for conversation_id, rows in train_conversations.items()
    }
    unknown = set().union(*required.values()) - catalog
    if unknown:
        raise ValueError(f"Training conversations require unknown tools: {sorted(unknown)}")

    active: set[str] = set()
    introduction: dict[str, int] = {}
    conversation_count = len(required)
    for phase in range(phase_count):
        if phase == phase_count - 1:
            active.update(catalog)
        else:
            target = math.ceil(conversation_count * (phase + 1) / phase_count)
            while _released_count(required, active) < target:
                candidate = _best_coverage_expansion(required, active, seed)
                if candidate is None:
                    raise ValueError("Could not extend the tool schedule")
                active.update(candidate)
            tool_target = math.ceil(len(catalog) * (phase + 1) / phase_count)
            _fill_tool_target(required, catalog, active, tool_target, seed)
        for tool in sorted(active):
            introduction.setdefault(tool, phase)
    return dict(sorted(introduction.items()))


def _best_coverage_expansion(
    required: dict[str, set[str]], active: set[str], seed: int
) -> set[str] | None:
    released = {
        conversation_id
        for conversation_id, tools in required.items()
        if tools <= active
    }
    candidates: list[tuple[float, int, int, str, set[str]]] = []
    for conversation_id, tools in required.items():
        if conversation_id in released:
            continue
        missing = tools - active
        if not missing:
            continue
        expanded = active | missing
        newly_released = sum(
            other_id not in released and other_tools <= expanded
            for other_id, other_tools in required.items()
        )
        tie_break = hashlib.sha256(
            f"{seed}:{conversation_id}".encode("utf-8")
        ).hexdigest()
        candidates.append(
            (
                newly_released / len(missing),
                newly_released,
                -len(missing),
                tie_break,
                missing,
            )
        )
    return max(candidates, default=None, key=lambda item: item[:-1])[-1]


def _released_count(required: dict[str, set[str]], active: set[str]) -> int:
    return sum(tools <= active for tools in required.values())


def _fill_tool_target(
    required: dict[str, set[str]],
    catalog: set[str],
    active: set[str],
    target: int,
    seed: int,
) -> None:
    while len(active) < target:
        before = _released_count(required, active)
        candidates = []
        for tool in catalog - active:
            release_delta = _released_count(required, active | {tool}) - before
            tie_break = hashlib.sha256(
                f"{seed}:fill:{tool}".encode("utf-8")
            ).hexdigest()
            candidates.append((release_delta, tie_break, tool))
        if not candidates:
            raise ValueError("Could not fill the cumulative tool target")
        active.add(min(candidates)[-1])


def index_conversations(
    records: Sequence[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    sample_ids: set[str] = set()
    for record in records:
        sample_id = str(record["sample_id"])
        if sample_id in sample_ids:
            raise ValueError(f"Duplicate sample_id: {sample_id}")
        sample_ids.add(sample_id)
        required = set(map(str, record["pipeline"]))
        available = set(available_tool_names(record))
        if not required <= available:
            raise ValueError(
                f"{sample_id} requires unavailable tools: {sorted(required - available)}"
            )
        grouped[str(record["conversation_id"])].append(record)
    return {
        conversation_id: sorted(rows, key=lambda row: (row.get("turn_index", 0), row["sample_id"]))
        for conversation_id, rows in grouped.items()
    }


def annotate_conversations(
    conversations: dict[str, list[dict[str, Any]]],
    introduction: dict[str, int],
) -> dict[str, dict[str, Any]]:
    annotated: dict[str, dict[str, Any]] = {}
    for conversation_id, rows in conversations.items():
        required = sorted({tool for row in rows for tool in row["pipeline"]})
        release = max((introduction[tool] for tool in required), default=0)
        required_phases = {introduction[tool] for tool in required}
        annotated[conversation_id] = {
            "release_phase": release,
            "required_tools": required,
            "composition": len(required_phases) > 1,
            "sample_ids": [str(row["sample_id"]) for row in rows],
        }
    return annotated


def phase_buckets(
    conversations: dict[str, dict[str, Any]], phase: int
) -> dict[str, Any]:
    def selected(predicate: Any) -> dict[str, list[str]]:
        ids = sorted(
            conversation_id
            for conversation_id, item in conversations.items()
            if predicate(item)
        )
        return {
            "conversation_ids": ids,
            "sample_ids": sorted(
                sample_id
                for conversation_id in ids
                for sample_id in conversations[conversation_id]["sample_ids"]
            ),
        }

    return {
        "new": selected(lambda item: item["release_phase"] == phase),
        "old": selected(lambda item: item["release_phase"] < phase),
        "composition": selected(
            lambda item: item["release_phase"] == phase and item["composition"]
        ),
        "all_seen": selected(lambda item: item["release_phase"] <= phase),
        "unreleased": selected(lambda item: item["release_phase"] > phase),
    }


def available_tool_names(record: dict[str, Any]) -> list[str]:
    names = []
    for tool in record["available_tools"]:
        name = tool.get("name") if isinstance(tool, dict) else tool
        if not isinstance(name, str) or not name:
            raise ValueError(f"Invalid available tool in {record['sample_id']}")
        names.append(name)
    return names


def _validate_split_disjointness(
    conversations: dict[str, dict[str, list[dict[str, Any]]]],
) -> None:
    for left, right in (("train", "validation"), ("train", "heldout"), ("validation", "heldout")):
        overlap = set(conversations[left]) & set(conversations[right])
        if overlap:
            raise ValueError(f"Conversation overlap between {left} and {right}: {sorted(overlap)}")


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def object_sha256(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


if __name__ == "__main__":
    main()
