from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from shark.data.toolhop import load_toolhop_records
from shark.data.toolhop_audit import audit_records
from shark.schema import Stage, Task


DEFAULT_BFCL_SEED = 20260719
SANDBOX_IDS_SHA256 = "33aa8b31b5398ae3c829cb4e1c9b3136363ffa0f28705816c66149b3f849a3e0"
RAPID_API_TOOLS = frozenset({"search_lat_lon", "search_location_around_lat_lon",
                           "search_weather_around_lat_lon", "search_stock", "convert_currency"})


def sandbox_paper_ids(base_records: list[dict[str, Any]]) -> set[str]:
    return {row["task_id"] + "_all_tools" for row in base_records
            if not set(row["available_tools"]) & RAPID_API_TOOLS}


def load_toolhop(path: Path, *, paper_subset: bool = True) -> list[dict[str, Any]]:
    """Parse data without executing any embedded tool source."""
    records = load_toolhop_records(Path(path))
    if not paper_subset:
        return records
    audit = audit_records(records)
    if len(records) != 995 or audit["unsafe_task_count"] != 5:
        raise ValueError("ToolHop snapshot differs from the paper's 995/990 protocol")
    excluded = set(audit["unsafe_task_ids"])
    return [record for record in records if record["task_id"] not in excluded]


def load_toolsandbox(
    path: Path | None = None, *, seed: int = 0, require_paper_count: bool = True
) -> list[dict[str, Any]]:
    """Load the paper's 91 local scenarios in all-tools mode, or a JSONL export.

    Evaluation constraints and initial states are evaluator-side fields, not
    planner inputs. Live environment execution remains with ToolSandbox.
    """
    if path is None:
        from shark.data.toolsandbox import load_toolsandbox_records

        base = [record.to_dict() for record in load_toolsandbox_records("base", seed)]
        selected = sandbox_paper_ids(base)
        records = [record.to_dict() for record in load_toolsandbox_records("all-tools", seed)
                   if record.task_id in selected]
    else:
        records = read_jsonl(Path(path))
    seen = set()
    for record in records:
        if record.get("benchmark") != "ToolSandbox":
            raise ValueError("Expected ToolSandbox records")
        key = record["task_id"]
        if key in seen or not record.get("task_text", "").strip():
            raise ValueError("Duplicate or empty ToolSandbox task")
        seen.add(key)
        for field in ("available_tools", "initial_state", "milestones", "minefields"):
            if field not in record:
                raise ValueError(f"ToolSandbox record lacks {field}")
    if require_paper_count:
        digest = hashlib.sha256(("\n".join(sorted(seen)) + "\n").encode()).hexdigest()
        if len(records) != 91 or digest != SANDBOX_IDS_SHA256:
            raise ValueError("ToolSandbox task IDs differ from the archived 91-task all-tools manifest")
    return records


def planner_input(record: dict[str, Any]) -> dict[str, Any]:
    """Never pass reference answers, gold routes, or evaluator state to models."""
    return {
        "task_id": record.get("task_id", record.get("sample_id")),
        "task_text": record["task_text"],
        "available_tools": copy.deepcopy(record["available_tools"]),
    }


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows or not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"Expected non-empty JSONL objects in {path.name}")
    return rows


@dataclass
class BFCLStream:
    root: Path
    records: dict[str, list[dict[str, Any]]]
    manifest: dict[str, Any]

    def phase(self, index: int) -> dict[str, Any]:
        if index not in range(len(self.manifest["phases"])):
            raise ValueError("Phase index is outside this stream")
        return self.manifest["phases"][index]

    def update_steps(self) -> list[dict[str, Any]]:
        """Post-Startup release steps. Never includes data for refitting Startup."""
        if "post_startup_updates" not in self.manifest:
            raise ValueError("Select updates=3, 16, or 76 to use update_steps()")
        return copy.deepcopy(self.manifest["phases"][1:])

    def tasks(self, split: str, phase: int, *, new_only: bool | None = None) -> list[dict[str, Any]]:
        if split not in self.records:
            raise ValueError("Split must be train, validation, or heldout")
        if new_only is None:
            new_only = split == "train"
        definition = self.phase(phase)
        bucket = "new" if new_only else "all_seen"
        ids = set(definition["splits"][split][bucket]["sample_ids"])
        active = set(definition["active_tools"])
        rows = []
        for record in self.records[split]:
            if record["sample_id"] in ids:
                row = copy.deepcopy(record)
                row["available_tools"] = [tool for tool in row["available_tools"] if tool["name"] in active]
                rows.append(row)
        return rows

    def paper_checkpoints(self) -> list[dict[str, Any]]:
        rows = []
        indices = [p["phase"] for p in self.manifest["phases"]
                   if len(p["active_tools"]) in (52, 77, 103, 128)]
        for label, phase in zip(("Startup", "Inc. 1", "Inc. 2", "Inc. 3"), indices):
            item = self.phase(phase)
            rows.append({
                "checkpoint": label, "phase": phase,
                "active_tools": len(item["active_tools"]),
                "train_conversations": len(item["splits"]["train"]["all_seen"]["conversation_ids"]),
                "heldout_conversations": len(item["splits"]["heldout"]["all_seen"]["conversation_ids"]),
                "heldout_turns": len(item["splits"]["heldout"]["all_seen"]["sample_ids"]),
            })
        return rows

    def planning_tasks(self) -> tuple[dict[str, list[Task]], list[Stage]]:
        splits = {}
        for split, rows in self.records.items():
            splits["test" if split == "heldout" else split] = [Task(
                task_id=row["sample_id"], conversation_id=row["conversation_id"],
                turn_index=row["turn_index"], task_text=row["task_text"],
                tools=tuple(row["available_tools"]), reference_pipeline=tuple(row["pipeline"]),
            ) for row in rows]
        stages = [Stage(
            index=item["phase"], new_tools=tuple(item["new_tools"]),
            active_tools=tuple(item["active_tools"]),
            train_task_ids=tuple(item["splits"]["train"]["new"]["sample_ids"]),
            validation_task_ids=tuple(item["splits"]["validation"]["all_seen"]["sample_ids"]),
            test_task_ids=tuple(item["splits"]["heldout"]["all_seen"]["sample_ids"]),
        ) for item in self.manifest["phases"]]
        return splits, stages


def release_path(root: Path, name: str) -> Path:
    path = root / name
    if Path(name).is_absolute() or ".." in Path(name).parts or path.is_symlink():
        raise ValueError("Invalid release path")
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("Release file escapes the dataset directory")
    return path


def load_bfcl_stream(
    root: Path, *, seed: int | None = None, updates: int | None = None
) -> BFCLStream:
    root = Path(root)
    if updates is not None and updates not in (3, 16, 76):
        raise ValueError("updates must be 3, 16, or 76")
    metadata = json.loads((root / "dataset.json").read_text(encoding="utf-8"))
    if metadata.get("source_version") != "BFCL_v4_multi_turn_base":
        raise ValueError("This loader expects the published BFCL v4 stream")
    records = {split: read_jsonl(root / "splits" / f"{split}.jsonl") for split in ("train", "validation", "heldout")}
    default_seed = int(metadata.get("default_seed", DEFAULT_BFCL_SEED))
    seed = default_seed if seed is None else seed
    if "base_stream" in metadata:
        if seed != default_seed:
            raise ValueError("This bundle contains one reference configuration. Build a custom stream for a different seed.")
        manifest = json.loads(release_path(root, metadata["base_stream"]).read_text(encoding="utf-8"))
    else:
        if seed not in metadata.get("seeds", []):
            raise ValueError("The requested seed is not included in this legacy bundle")
        manifest = json.loads((root / "streams" / f"seed-{seed}.json").read_text(encoding="utf-8"))
    from shark.data.stream_builder import build_manifest

    rebuilt = build_manifest(records, {s: root / "splits" / f"{s}.jsonl" for s in records}, phase_count=5, seed=seed)
    for field in ("tool_introduction_phase", "conversation_release", "phases"):
        if manifest[field] != rebuilt[field]:
            raise ValueError(f"Stream validation failed for {field}")
    if updates is not None:
        from shark.data.refined_stream import build_update_manifest

        refined_path = metadata.get("update_settings", {}).get(str(updates))
        if not refined_path:
            raise ValueError("This release lacks update-frequency settings. Download BFCL-stream.zip.")
        refined = json.loads(release_path(root, refined_path).read_text(encoding="utf-8"))
        if refined != build_update_manifest(manifest, updates):
            raise ValueError("Update-frequency manifest differs from its deterministic reconstruction")
        manifest = refined
    return BFCLStream(root, records, manifest)

