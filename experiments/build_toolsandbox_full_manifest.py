#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--guidance-data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-records", type=int, default=91)
    args = parser.parse_args()

    source = args.guidance_data.read_bytes()
    rows = [json.loads(line) for line in source.splitlines() if line.strip()]
    if len(rows) != args.expected_records:
        raise ValueError(
            f"Expected {args.expected_records} executable scenarios, got {len(rows)}"
        )
    task_ids = [str(row["task_id"]).removesuffix("_all_tools") + "_all_tools" for row in rows]
    if len(task_ids) != len(set(task_ids)):
        raise ValueError("ToolSandbox guidance contains duplicate task IDs")
    manifest = {
        "manifest_version": "toolsandbox-full-local-executable-v1",
        "scope": "all locally executable non-RapidAPI scenarios",
        "exclusion_rule": (
            "Only scenarios requiring externally hosted RapidAPI services are absent; "
            "no task is filtered by difficulty, model output, or reward."
        ),
        "source": str(args.guidance_data.resolve()),
        "source_sha256": hashlib.sha256(source).hexdigest(),
        "records": len(rows),
        "training_task_ids": task_ids,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({"records": len(rows), "output": str(args.output)}))


if __name__ == "__main__":
    main()
