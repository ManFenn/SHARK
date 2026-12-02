#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
from typing import Any

from cag.planning.teacher_sampling import (
    build_candidate_scoring_prompt,
    parse_candidate_scores,
    softmax_candidate_weights,
)
from run_bfcl_executor_pair import load_generated_pipelines
from sample_bfcl_acil_policies import sha256_file


def main() -> None:
    import httpx
    from openai import OpenAI

    parser = argparse.ArgumentParser()
    parser.add_argument("--pipeline-data", type=Path, required=True)
    parser.add_argument(
        "--evaluation-split", choices=("train", "validation"), required=True
    )
    parser.add_argument("--planner-metrics", type=Path)
    parser.add_argument("--planner-split", choices=("train", "validation"))
    parser.add_argument("--policy-sample", type=Path, action="append")
    parser.add_argument(
        "--include-gold-anchor",
        action="store_true",
        help="Include the recorded pipeline as a teacher-scoring control",
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8030/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0, help="0 scores all covered rows")
    parser.add_argument("--temperature", type=float, default=0.001)
    parser.add_argument("--weight-temperature", type=float, default=0.2)
    parser.add_argument("--candidate-order-seed", type=int, default=20260717)
    args = parser.parse_args()

    if args.planner_metrics is None and not args.policy_sample:
        parser.error("Provide --planner-metrics or at least one --policy-sample")
    if args.planner_metrics is not None and args.planner_split is None:
        parser.error("--planner-split is required with --planner-metrics")
    if args.limit < 0:
        parser.error("--limit must be non-negative")

    rows = sorted(_read_jsonl(args.pipeline_data), key=lambda row: row["sample_id"])
    predictions = (
        load_generated_pipelines(args.planner_metrics, args.planner_split)
        if args.planner_metrics is not None
        else {}
    )
    sampled = load_sampled_pipelines(args.policy_sample or [])
    policy_sample_sha256s = sorted(
        sha256_file(path) for path in (args.policy_sample or [])
    )
    covered = set(predictions) | set(sampled)
    rows = [row for row in rows if row["sample_id"] in covered]
    if args.limit:
        rows = rows[: args.limit]
    client = OpenAI(
        api_key="EMPTY",
        base_url=args.base_url,
        http_client=httpx.Client(trust_env=False),
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in rows:
            candidates = candidate_plans(
                predictions.get(row["sample_id"]),
                row["pipeline"],
                sampled.get(row["sample_id"], []),
                include_gold=args.include_gold_anchor,
            )
            candidates = order_candidates(
                candidates,
                str(row["sample_id"]),
                seed=args.candidate_order_seed,
            )
            result: dict[str, Any] = {
                "protocol": "cag.teacher-pipeline-score.v2",
                "evaluation_split": args.evaluation_split,
                "heldout_read": False,
                "gold_anchor_included": args.include_gold_anchor,
                "teacher_score_role": "sequence_prior_only",
                "policy_sample_sha256s": policy_sample_sha256s,
                "sample_id": row["sample_id"],
                "task_text": row["task_text"],
                "teacher_model": args.model,
                "candidate_order_seed": args.candidate_order_seed,
                "candidates": candidates,
            }
            try:
                response = client.chat.completions.create(
                    model=args.model,
                    messages=build_candidate_scoring_prompt(
                        row["task_text"],
                        [candidate["pipeline"] for candidate in candidates],
                        row["available_tools"],
                    ),
                    temperature=args.temperature,
                )
                content = response.choices[0].message.content or ""
                scores = parse_candidate_scores(content, len(candidates))
                result.update(
                    {
                        "status": "ok",
                        "scores": scores,
                        "weights": softmax_candidate_weights(
                            scores, temperature=args.weight_temperature
                        ),
                        "raw_response": content,
                    }
                )
            except Exception as error:
                result.update(
                    {
                        "status": "error",
                        "error": f"{type(error).__name__}: {error}",
                    }
                )
            handle.write(json.dumps(result, ensure_ascii=True) + "\n")
            handle.flush()


def candidate_plans(
    predicted: list[str] | None,
    gold: list[str],
    sampled: list[list[str]] | None = None,
    *,
    include_gold: bool = True,
) -> list[dict[str, Any]]:
    proposals = []
    if predicted is not None:
        proposals.append(("acil", predicted))
    proposals.extend(
        (f"on_policy_{index}", pipeline)
        for index, pipeline in enumerate(sampled or [])
    )
    if include_gold:
        proposals.append(("gold_anchor", gold))
    proposals.append(("empty", []))
    if predicted is not None and len(predicted) > 1:
        proposals.extend(
            [
                ("drop_tail", predicted[:-1]),
                ("reverse", list(reversed(predicted))),
            ]
        )
    candidates: list[dict[str, Any]] = []
    seen: dict[tuple[str, ...], int] = {}
    for source, pipeline in proposals:
        key = tuple(pipeline)
        if key in seen:
            candidates[seen[key]]["sources"].append(source)
            continue
        seen[key] = len(candidates)
        candidates.append({"sources": [source], "pipeline": list(pipeline)})
    return candidates


def load_sampled_pipelines(paths: list[Path]) -> dict[str, list[list[str]]]:
    sampled: dict[str, list[list[str]]] = {}
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        traces = payload["traces"]["train"]
        for sample_id, trace in traces.items():
            pipeline = [str(action) for action in trace["pipeline"]]
            values = sampled.setdefault(str(sample_id), [])
            if pipeline not in values:
                values.append(pipeline)
    return sampled


def order_candidates(
    candidates: list[dict[str, Any]], sample_id: str, *, seed: int
) -> list[dict[str, Any]]:
    digest = hashlib.sha256(f"{seed}:{sample_id}".encode("utf-8")).digest()
    generator = random.Random(int.from_bytes(digest[:8], "big"))
    ordered = [dict(candidate) for candidate in candidates]
    generator.shuffle(ordered)
    return ordered


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


if __name__ == "__main__":
    main()
