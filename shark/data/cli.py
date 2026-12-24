from __future__ import annotations

import argparse
import json
from pathlib import Path

from shark.data.loaders import load_bfcl_stream, load_toolhop, load_toolsandbox


def main() -> None:
    parser = argparse.ArgumentParser(description="Load and inspect SHARK benchmark data without running models")
    sub = parser.add_subparsers(dest="benchmark", required=True)
    hop = sub.add_parser("toolhop")
    hop.add_argument("--path", type=Path, required=True)
    hop.add_argument("--all-995", action="store_true")
    sandbox = sub.add_parser("toolsandbox")
    sandbox.add_argument("--path", type=Path)
    sandbox.add_argument("--seed", type=int, default=0)
    sandbox.add_argument("--export", type=Path)
    bfcl = sub.add_parser("bfcl")
    bfcl.add_argument("--path", type=Path, required=True)
    bfcl.add_argument("--seed", type=int, help="Override only when that seed is bundled")
    bfcl.add_argument("--updates", type=int, choices=(3, 16, 76),
                      help="Post-Startup tool releases, all sharing one Startup checkpoint")
    args = parser.parse_args()
    if args.benchmark == "bfcl":
        stream = load_bfcl_stream(args.path, seed=args.seed, updates=args.updates)
        result = {"benchmark": "SHARK-BFCL", "seed": stream.manifest["seed"],
                  "splits": {s: {"turns": len(r), "conversations": len({x['conversation_id'] for x in r})} for s, r in stream.records.items()},
                  "checkpoints": stream.paper_checkpoints()}
        if args.updates is not None:
            result["post_startup_updates"] = args.updates
            result["training_policy"] = stream.manifest["training_policy"]
            result["releases"] = [{"phase": p["phase"], "new_tools": len(p["new_tools"]),
                "active_tools": len(p["active_tools"]),
                "new_train_turns": len(p["splits"]["train"]["new"]["sample_ids"])}
                for p in stream.update_steps()]
    else:
        rows = load_toolhop(args.path, paper_subset=not args.all_995) if args.benchmark == "toolhop" else load_toolsandbox(args.path, seed=args.seed)
        if args.benchmark == "toolsandbox" and args.export:
            args.export.parent.mkdir(parents=True, exist_ok=True)
            args.export.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
        result = {"benchmark": args.benchmark, "tasks": len(rows), "task_ids": [row["task_id"] for row in rows]}
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
