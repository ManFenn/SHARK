#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from cag.data.schema import validate_records
from cag.data.toolsandbox_adapter import load_toolsandbox_records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=("base", "all-tools", "all"), default="base")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    records = validate_records(load_toolsandbox_records(args.variant, args.seed))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record.to_dict(), ensure_ascii=True) + "\n")

    tool_hint_records = sum(
        any(node.tool_hints for node in record.milestones.nodes) for record in records
    )
    print(
        json.dumps(
            {
                "records": len(records),
                "records_with_milestone_tool_hints": tool_hint_records,
                "output": str(args.output),
                "variant": args.variant,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()

