#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from shark.data.stream_builder import object_sha256, phase_buckets


PROTOCOL_VERSION = 1
UPDATE_SETTINGS = {3: 999, 16: 5, 76: 1}


def build_update_manifest(base: dict[str, Any], updates: int) -> dict[str, Any]:
    """Reproduce the paper's tool-release granularity, without refitting Startup."""
    if updates not in UPDATE_SETTINGS:
        raise ValueError("updates must be 3, 16, or 76")
    result = build_refined_manifest(
        base, base_manifest_path=Path("streams/base.json"),
        startup_base_phases=2, tools_per_increment=UPDATE_SETTINGS[updates],
    )
    if result["phase_count"] != updates + 1:
        raise ValueError("The base stream does not yield the requested paper update count")
    startup = result["phases"][0]
    if startup["active_tools"] != base["phases"][1]["active_tools"]:
        raise ValueError("Refinement changed Startup tools")
    for split in base["sources"]:
        if startup["splits"][split]["all_seen"] != base["phases"][1]["splits"][split]["all_seen"]:
            raise ValueError("Refinement changed the Startup population")
    result.pop("manifest_sha256")
    result["scope"] = "SHARK BFCL update-frequency protocol with a shared Startup checkpoint"
    result["post_startup_updates"] = updates
    result["training_policy"] = {
        "reuse_startup_checkpoint": True,
        "startup_raw_phases": [0, 1],
        "startup_fit": "one joint fit of the merged Startup prefix rows, then shared across schedules",
        "startup_discount": 1.0,
        "per_nonempty_update_discount": 0.9,
        "empty_release_head_unchanged": True,
        "supervision": "fixed released reference-prefix targets from the original BFCL head experiment",
        "raw_replay": False,
        "empty_releases_preserved": True,
    }
    result["manifest_sha256"] = object_sha256(result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Refine an existing BFCL add-only stream while preserving its Startup "
            "set and macro-phase tool order"
        )
    )
    parser.add_argument("--base-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--startup-base-phases", type=int, default=2)
    parser.add_argument("--tools-per-increment", type=int, required=True)
    args = parser.parse_args()

    base = json.loads(args.base_manifest.read_text(encoding="utf-8"))
    manifest = build_refined_manifest(
        base,
        base_manifest_path=args.base_manifest,
        startup_base_phases=args.startup_base_phases,
        tools_per_increment=args.tools_per_increment,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "phase_count": manifest["phase_count"],
                "startup_tools": len(manifest["phases"][0]["new_tools"]),
                "increment_tool_counts": [
                    len(phase["new_tools"]) for phase in manifest["phases"][1:]
                ],
                "manifest_sha256": manifest["manifest_sha256"],
            },
            sort_keys=True,
        )
    )


def build_refined_manifest(
    base: dict[str, Any],
    *,
    base_manifest_path: Path,
    startup_base_phases: int,
    tools_per_increment: int,
) -> dict[str, Any]:
    base_phases = list(base.get("phases", []))
    if not 0 < startup_base_phases < len(base_phases):
        raise ValueError("startup_base_phases must leave at least one increment")
    if tools_per_increment <= 0:
        raise ValueError("tools_per_increment must be positive")
    introduction = {
        str(tool): int(phase)
        for tool, phase in base["tool_introduction_phase"].items()
    }
    if sorted(phase["phase"] for phase in base_phases) != list(range(len(base_phases))):
        raise ValueError("Base phases must be consecutive and zero-indexed")

    startup_tools = sorted(
        tool for tool, phase in introduction.items() if phase < startup_base_phases
    )
    if not startup_tools:
        raise ValueError("Startup cannot be empty")
    active = set(startup_tools)
    train_release = base["conversation_release"]["train"]
    increment_chunks: list[dict[str, Any]] = []
    for base_phase in range(startup_base_phases, len(base_phases)):
        group = sorted(tool for tool, phase in introduction.items() if phase == base_phase)
        ordered = order_tools_for_release(
            group,
            active_tools=active,
            train_conversations=train_release,
            seed=int(base["seed"]),
            base_phase=base_phase,
        )
        for chunk in chunks(ordered, tools_per_increment):
            increment_chunks.append(
                {"base_phase": base_phase, "tools": list(chunk)}
            )
            active.update(chunk)

    all_tools = set(introduction)
    if active != all_tools:
        raise AssertionError("Refined stream did not schedule every base tool")
    refined_introduction = {tool: 0 for tool in startup_tools}
    for phase_index, item in enumerate(increment_chunks, 1):
        for tool in item["tools"]:
            refined_introduction[tool] = phase_index

    release = reannotate_conversations(
        base["conversation_release"], refined_introduction
    )
    phases = []
    active = set()
    phase_specs = [
        {"base_phases": list(range(startup_base_phases)), "tools": startup_tools}
    ] + [
        {"base_phases": [item["base_phase"]], "tools": item["tools"]}
        for item in increment_chunks
    ]
    for phase_index, spec in enumerate(phase_specs):
        active.update(spec["tools"])
        phases.append(
            {
                "phase": phase_index,
                "source_base_phases": spec["base_phases"],
                "new_tools": sorted(spec["tools"]),
                "active_tools": sorted(active),
                "splits": {
                    split: phase_buckets(items, phase_index)
                    for split, items in release.items()
                },
            }
        )

    manifest: dict[str, Any] = {
        "protocol_version": PROTOCOL_VERSION,
        "scope": "refined ACIL-specific add-only BFCL stream",
        "official_bfcl_leaderboard_protocol": False,
        "generalization_claim": False,
        "phase_count": len(phases),
        "startup_phase_count": 1,
        "seed": int(base["seed"]),
        "sources": base["sources"],
        "base_manifest": str(base_manifest_path),
        "base_manifest_sha256": str(base["manifest_sha256"]),
        "startup_base_phases": startup_base_phases,
        "tools_per_increment": tools_per_increment,
        "schedule_rule": (
            "merge the first base phases into one fixed Startup; preserve each "
            "remaining base-phase boundary; within a boundary greedily order one "
            "tool at a time by newly released training conversations and fractional "
            "pending-conversation coverage, with SHA256 tie-breaking; then chunk by "
            "the declared tools-per-increment"
        ),
        "raw_replay": False,
        "tool_introduction_phase": dict(sorted(refined_introduction.items())),
        "tool_schedule_sha256": object_sha256(refined_introduction),
        "conversation_release": release,
        "phases": phases,
        "boundary": base.get("boundary"),
    }
    manifest["manifest_sha256"] = object_sha256(manifest)
    return manifest


def order_tools_for_release(
    tools: Iterable[str],
    *,
    active_tools: set[str],
    train_conversations: dict[str, dict[str, Any]],
    seed: int,
    base_phase: int,
) -> list[str]:
    remaining = set(map(str, tools))
    active = set(active_tools)
    ordered: list[str] = []
    required = {
        conversation_id: set(map(str, item["required_tools"]))
        for conversation_id, item in train_conversations.items()
    }
    while remaining:
        pending = [tool_set for tool_set in required.values() if not tool_set <= active]

        def score(tool: str) -> tuple[float, float, int, str]:
            expanded = active | {tool}
            immediate = sum(tool_set <= expanded for tool_set in pending)
            fractional = sum(
                1.0 / len(tool_set - active)
                for tool_set in pending
                if tool in tool_set
            )
            frequency = sum(tool in tool_set for tool_set in pending)
            tie = hashlib.sha256(
                f"{seed}:refine:{base_phase}:{tool}".encode("utf-8")
            ).hexdigest()
            return float(immediate), fractional, frequency, tie

        selected = max(remaining, key=score)
        ordered.append(selected)
        active.add(selected)
        remaining.remove(selected)
    return ordered


def reannotate_conversations(
    base_release: dict[str, dict[str, dict[str, Any]]],
    introduction: dict[str, int],
) -> dict[str, dict[str, dict[str, Any]]]:
    result: dict[str, dict[str, dict[str, Any]]] = {}
    for split, conversations in base_release.items():
        result[split] = {}
        for conversation_id, item in conversations.items():
            required = list(map(str, item["required_tools"]))
            unknown = set(required) - set(introduction)
            if unknown:
                raise ValueError(
                    f"{split}/{conversation_id} requires unknown tools: {sorted(unknown)}"
                )
            phases = {introduction[tool] for tool in required}
            result[split][conversation_id] = {
                **item,
                "release_phase": max(phases, default=0),
                "composition": len(phases) > 1,
            }
    return result


def chunks(items: list[str], size: int) -> Iterable[list[str]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


if __name__ == "__main__":
    main()
