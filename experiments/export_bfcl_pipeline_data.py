#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

from cag.data.bfcl_adapter import load_bfcl_pipeline_records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--category", action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--first-turn-only", action="store_true")
    args = parser.parse_args()

    records = [
        record
        for category in args.category
        for record in load_bfcl_pipeline_records(
            args.data_dir, category, first_turn_only=args.first_turn_only
        )
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(json.dumps(record.to_dict(), sort_keys=True) + "\n" for record in records),
        encoding="utf-8",
    )
    pipeline_lengths = [len(record.pipeline) for record in records]
    summary = {
        "records": len(records),
        "conversations": len({record.conversation_id for record in records}),
        "categories": dict(Counter(record.category for record in records)),
        "structures": dict(Counter(record.structure for record in records)),
        "records_with_missing_gold_tools": sum(
            bool(record.missing_gold_tools) for record in records
        ),
        "records_with_unavailable_required_tools": sum(
            bool(record.unavailable_required_tools) for record in records
        ),
        "unique_tools": len({action for record in records for action in record.pipeline}),
        "pipeline_length": {
            "min": min(pipeline_lengths, default=0),
            "median": float(statistics.median(pipeline_lengths))
            if pipeline_lengths
            else 0.0,
            "max": max(pipeline_lengths, default=0),
        },
        "first_turn_only": args.first_turn_only,
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
