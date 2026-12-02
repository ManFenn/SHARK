#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a ToolSandbox ACIL head from one best positive pipeline per task"
    )
    parser.add_argument("--evaluations", type=Path, action="append", required=True)
    parser.add_argument("--guidance-data", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--ridge", type=float, default=0.001)
    parser.add_argument("--semantic-prior-scale", type=float, default=0.1)
    parser.add_argument("--generation-batch-size", type=int, default=1)
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    input_dir = args.output_dir / "positive-hard-input"
    input_path = input_dir / "positive-hard.jsonl"
    manifest_path = input_dir / "manifest.json"
    args.output_dir.mkdir(parents=True, exist_ok=True)

    prepare_command = [
        sys.executable,
        str(script_dir / "prepare_toolsandbox_p0_ablation_inputs.py"),
    ]
    for path in args.evaluations:
        prepare_command.extend(["--evaluations", str(path)])
    prepare_command.extend(["--output-dir", str(input_dir)])
    subprocess.run(prepare_command, check=True)

    train_command = [
        sys.executable,
        str(script_dir / "train_toolsandbox_outcome_acil.py"),
        "--evaluations",
        str(input_path),
        "--guidance-data",
        str(args.guidance_data),
        "--model",
        args.model,
        "--device",
        args.device,
        "--output-dir",
        str(args.output_dir),
        "--reward-field",
        "similarity",
        "--minimum-reward",
        "1e-8",
        "--pipeline-weighting",
        "raw",
        "--ridge",
        str(args.ridge),
        "--semantic-prior-scale",
        str(args.semantic_prior_scale),
        "--feature-prompt",
        "routing",
        "--generation-batch-size",
        str(args.generation_batch_size),
    ]
    completed = subprocess.run(
        train_command,
        check=True,
        capture_output=True,
        text=True,
    )
    (args.output_dir / "fit-stdout.json").write_text(
        completed.stdout, encoding="utf-8"
    )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    protocol = {
        "protocol": "qwen32-positive-hard-acil-v1",
        "selection": "highest positive ToolSandbox similarity per task",
        "target_type": "one hard pipeline per supported task",
        "source_evaluations": [str(path.resolve()) for path in args.evaluations],
        "positive_hard_input": manifest["arms"]["positive-hard"],
        "ridge": args.ridge,
        "semantic_prior_scale": args.semantic_prior_scale,
        "feature_prompt": "routing",
    }
    (args.output_dir / "training-protocol.json").write_text(
        json.dumps(protocol, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(protocol, sort_keys=True))


if __name__ == "__main__":
    main()
