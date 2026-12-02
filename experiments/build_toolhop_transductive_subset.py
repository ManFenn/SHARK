#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from cag.data.toolhop_adapter import load_toolhop_records
from cag.execution.toolhop_runner import deduplicate_tool_contracts
from run_toolhop_pair import select_records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Maximum safe tasks; 0 writes the complete audited-safe dataset.",
    )
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be non-negative")

    records = load_toolhop_records(args.dataset)
    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    unsafe = set(map(str, audit["unsafe_task_ids"]))
    selected = select_records(
        [row for row in records if row["task_id"] not in unsafe], [], args.limit
    )
    rows = [adaptation_row(row) for row in selected]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True, sort_keys=True) + "\n")
    manifest = {
        "protocol": "complete audited-safe ToolHop transductive adaptation pool"
        if args.limit == 0
        else "fixed stratified ToolHop-Safe transductive adaptation pool",
        "claim_scope": "transductive on-task adaptation",
        "generalization_claim": False,
        "reference_pipeline_role": "oracle receptivity screen only",
        "dataset": str(args.dataset.resolve()),
        "dataset_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
        "audit": str(args.audit.resolve()),
        "audit_sha256": hashlib.sha256(args.audit.read_bytes()).hexdigest(),
        "sample_count": len(rows),
        "selected_ids": [row["task_id"] for row in rows],
        "hop_distribution": {
            str(hop): sum(len(row["pipeline"]) == hop for row in selected)
            for hop in sorted({len(row["pipeline"]) for row in selected})
        },
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, sort_keys=True))


def adaptation_row(record: dict) -> dict:
    return {
        "benchmark": "ToolHop",
        "task_id": str(record["task_id"]),
        "conversation_id": str(record["task_id"]),
        "task_text": str(record["task_text"]),
        "available_tools": deduplicate_tool_contracts(record["available_tools"]),
    }


if __name__ == "__main__":
    main()
