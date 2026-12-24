#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260716)
    parser.add_argument("--train-fraction", type=float, default=0.7)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument(
        "--link-categories-by-conversation-suffix", action="store_true"
    )
    parser.add_argument("--reject-normalized-text-overlap", action="store_true")
    args = parser.parse_args()

    records = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines()]
    split_records, manifest = split_by_conversation(
        records,
        seed=args.seed,
        train_fraction=args.train_fraction,
        validation_fraction=args.validation_fraction,
        link_categories_by_conversation_suffix=(
            args.link_categories_by_conversation_suffix
        ),
        reject_normalized_text_overlap=args.reject_normalized_text_overlap,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for split, rows in split_records.items():
        (args.output_dir / f"{split}.jsonl").write_text(
            "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
            encoding="utf-8",
        )
    manifest["source"] = str(args.input)
    manifest["source_sha256"] = hashlib.sha256(args.input.read_bytes()).hexdigest()
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, sort_keys=True))


def split_by_conversation(
    records: list[dict[str, Any]],
    *,
    seed: int,
    train_fraction: float,
    validation_fraction: float,
    link_categories_by_conversation_suffix: bool = False,
    reject_normalized_text_overlap: bool = False,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be in (0, 1)")
    if not 0 <= validation_fraction < 1 - train_fraction:
        raise ValueError("validation_fraction leaves no heldout split")
    groups: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[
            split_group_key(
                record,
                link_categories_by_conversation_suffix=(
                    link_categories_by_conversation_suffix
                ),
            )
        ].append(record)
    group_members = {group_key: {group_key} for group_key in groups}
    if link_categories_by_conversation_suffix:
        groups, group_members = merge_groups_by_task_text(groups)

    assignments: dict[tuple[str, ...], str] = {}
    if link_categories_by_conversation_suffix:
        train_target = int(sum(map(len, group_members.values())) * train_fraction)
        validation_target = int(
            sum(map(len, group_members.values())) * validation_fraction
        )
        train_groups = select_weighted_subset(
            list(groups), group_members, train_target, seed=f"{seed}:linked:train"
        )
        remaining = [key for key in groups if key not in train_groups]
        validation_groups = select_weighted_subset(
            remaining,
            group_members,
            validation_target,
            seed=f"{seed}:linked:validation",
        )
        for group_key in groups:
            assignments[group_key] = (
                "train"
                if group_key in train_groups
                else "validation"
                if group_key in validation_groups
                else "heldout"
            )
        strata = {}
    else:
        strata: dict[str, list[tuple[str, ...]]] = defaultdict(list)
        for group_key in groups:
            strata[group_key[0]].append(group_key)
    for stratum, group_keys in sorted(strata.items()):
        ordered = sorted(group_keys)
        random.Random(f"{seed}:{stratum}").shuffle(ordered)
        train_end = int(len(ordered) * train_fraction)
        validation_end = train_end + int(len(ordered) * validation_fraction)
        for index, group_key in enumerate(ordered):
            split = (
                "train"
                if index < train_end
                else "validation"
                if index < validation_end
                else "heldout"
            )
            assignments[group_key] = split

    split_records: dict[str, list[dict[str, Any]]] = {
        "train": [],
        "validation": [],
        "heldout": [],
    }
    for group_key, rows in sorted(groups.items()):
        split_records[assignments[group_key]].extend(
            sorted(rows, key=lambda row: (row["conversation_id"], row["turn_index"]))
        )
    conversation_sets = {
        split: {row["conversation_id"] for row in rows}
        for split, rows in split_records.items()
    }
    group_sets = {
        split: {
            split_group_key(
                row,
                link_categories_by_conversation_suffix=(
                    link_categories_by_conversation_suffix
                ),
            )
            for row in rows
        }
        for split, rows in split_records.items()
    }
    if any(
        conversation_sets[left] & conversation_sets[right]
        for left, right in (
            ("train", "validation"),
            ("train", "heldout"),
            ("validation", "heldout"),
        )
    ):
        raise AssertionError("Conversation leakage across BFCL splits")
    overlap_pairs = (
        ("train", "validation"),
        ("train", "heldout"),
        ("validation", "heldout"),
    )
    group_overlap = {
        f"{left}_{right}": len(group_sets[left] & group_sets[right])
        for left, right in overlap_pairs
    }
    if any(group_overlap.values()):
        raise AssertionError("Linked conversation group leakage across BFCL splits")
    text_sets = {
        split: {normalize_task_text(row["task_text"]) for row in rows}
        for split, rows in split_records.items()
    }
    normalized_text_overlap = {
        f"{left}_{right}": len(text_sets[left] & text_sets[right])
        for left, right in overlap_pairs
    }
    if reject_normalized_text_overlap and any(normalized_text_overlap.values()):
        examples = {
            key: sorted(text_sets[left] & text_sets[right])[:3]
            for key, (left, right) in zip(normalized_text_overlap, overlap_pairs)
            if normalized_text_overlap[key]
        }
        raise AssertionError(
            "Normalized task text leakage across BFCL splits: "
            f"counts={normalized_text_overlap}, examples={examples}"
        )
    manifest = {
        "seed": seed,
        "train_fraction": train_fraction,
        "validation_fraction": validation_fraction,
        "heldout_fraction": 1 - train_fraction - validation_fraction,
        "link_categories_by_conversation_suffix": (
            link_categories_by_conversation_suffix
        ),
        "text_linked_components": sum(
            len(members) > 1 for members in group_members.values()
        ),
        "largest_text_linked_component": max(
            map(len, group_members.values()), default=0
        ),
        "splits": {
            split: {
                "records": len(rows),
                "conversations": len(conversation_sets[split]),
                "split_groups": len(group_sets[split]),
                "categories": dict(Counter(row["category"] for row in rows)),
                "empty_pipelines": sum(not row["pipeline"] for row in rows),
            }
            for split, rows in split_records.items()
        },
        "conversation_overlap": {
            "train_validation": 0,
            "train_heldout": 0,
            "validation_heldout": 0,
        },
        "split_group_overlap": group_overlap,
        "normalized_task_text_overlap": normalized_text_overlap,
    }
    return split_records, manifest


def split_group_key(
    record: dict[str, Any],
    *,
    link_categories_by_conversation_suffix: bool,
) -> tuple[str, ...]:
    category = str(record["category"])
    conversation_id = str(record["conversation_id"])
    if not link_categories_by_conversation_suffix:
        return category, conversation_id
    prefix = f"{category}_"
    if not conversation_id.startswith(prefix):
        raise ValueError(
            f"Conversation ID {conversation_id!r} does not start with {prefix!r}"
        )
    return ("linked", conversation_id[len(prefix) :])


def normalize_task_text(value: Any) -> str:
    return " ".join(str(value).lower().split())


def merge_groups_by_task_text(
    groups: dict[tuple[str, ...], list[dict[str, Any]]],
) -> tuple[
    dict[tuple[str, ...], list[dict[str, Any]]],
    dict[tuple[str, ...], set[tuple[str, ...]]],
]:
    parent = {key: key for key in groups}

    def find(key: tuple[str, ...]) -> tuple[str, ...]:
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def union(left: tuple[str, ...], right: tuple[str, ...]) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root == right_root:
            return
        if left_root > right_root:
            left_root, right_root = right_root, left_root
        parent[right_root] = left_root

    owners: dict[str, tuple[str, ...]] = {}
    for group_key, rows in sorted(groups.items()):
        for row in rows:
            text = normalize_task_text(row["task_text"])
            if text in owners:
                union(group_key, owners[text])
            else:
                owners[text] = group_key

    component_members: dict[tuple[str, ...], set[tuple[str, ...]]] = defaultdict(set)
    for group_key in groups:
        component_members[find(group_key)].add(group_key)
    merged: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    members_by_key: dict[tuple[str, ...], set[tuple[str, ...]]] = {}
    for members in component_members.values():
        component_key = ("component",) + tuple(
            ":".join(member) for member in sorted(members)
        )
        merged[component_key] = [
            row for member in sorted(members) for row in groups[member]
        ]
        members_by_key[component_key] = members
    return merged, members_by_key


def select_weighted_subset(
    group_keys: list[tuple[str, ...]],
    group_members: dict[tuple[str, ...], set[tuple[str, ...]]],
    target: int,
    *,
    seed: str,
) -> set[tuple[str, ...]]:
    ordered = sorted(group_keys)
    random.Random(seed).shuffle(ordered)
    paths: dict[int, tuple[tuple[str, ...], ...]] = {0: ()}
    for group_key in ordered:
        weight = len(group_members[group_key])
        for total, path in sorted(paths.items(), reverse=True):
            candidate = total + weight
            if candidate <= target and candidate not in paths:
                paths[candidate] = path + (group_key,)
    if target not in paths:
        raise ValueError(f"Cannot allocate exactly {target} linked conversation groups")
    return set(paths[target])


if __name__ == "__main__":
    main()
