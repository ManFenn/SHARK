from __future__ import annotations

from typing import Any


def planner_input_key(row: dict[str, Any]) -> tuple[str, tuple[str, ...]]:
    return (
        str(row["task_text"]),
        tuple(sorted(row.get("available_tools", ()))),
    )


def filter_identifiable_tasks(
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Keep planner inputs paired with exactly one oracle skill-set target."""

    targets_by_input: dict[tuple[str, tuple[str, ...]], set[tuple[str, ...]]] = {}
    for row in rows:
        target = tuple(sorted(row.get("oracle_required_skills", ())))
        targets_by_input.setdefault(planner_input_key(row), set()).add(target)
    return [
        row for row in rows if len(targets_by_input[planner_input_key(row)]) == 1
    ]
