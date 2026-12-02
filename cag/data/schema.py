from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Iterable


@dataclass(frozen=True)
class EvaluationNode:
    """One state or trajectory constraint in an evaluation DAG."""

    index: int
    constraint_types: tuple[str, ...]
    database_namespaces: tuple[str, ...]
    tool_hints: tuple[str, ...] = ()
    target_summaries: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class EvaluationGraph:
    """Milestone or minefield graph without forcing a total action order."""

    nodes: tuple[EvaluationNode, ...]
    edges: tuple[tuple[int, int], ...]

    def validate(self) -> None:
        indices = {node.index for node in self.nodes}
        if indices != set(range(len(self.nodes))):
            raise ValueError("Evaluation node indices must be contiguous from zero")
        for source, target in self.edges:
            if source not in indices or target not in indices:
                raise ValueError(f"DAG edge {(source, target)} references a missing node")
        _assert_acyclic(indices, self.edges)


@dataclass(frozen=True)
class DatasetRecord:
    """Task data needed by planning, execution, and lifecycle experiments."""

    task_id: str
    task_family: str
    benchmark: str
    task_text: str
    available_tools: tuple[str, ...]
    displayed_tool_order: tuple[str, ...]
    categories: tuple[str, ...]
    initial_state: dict[str, list[dict[str, Any]]]
    milestones: EvaluationGraph
    minefields: EvaluationGraph
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if not self.task_id or not self.task_text.strip():
            raise ValueError("Task ID and task text are required")
        if len(self.available_tools) != len(set(self.available_tools)):
            raise ValueError(f"Duplicate available tool in {self.task_id}")
        if set(self.displayed_tool_order) != set(self.available_tools):
            raise ValueError("Displayed tool order must be a permutation of available tools")
        self.milestones.validate()
        self.minefields.validate()

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)


def validate_records(records: Iterable[DatasetRecord]) -> list[DatasetRecord]:
    materialized = list(records)
    seen: set[str] = set()
    for record in materialized:
        record.validate()
        if record.task_id in seen:
            raise ValueError(f"Duplicate task ID: {record.task_id}")
        seen.add(record.task_id)
    return materialized


def _assert_acyclic(
    node_indices: set[int], edges: tuple[tuple[int, int], ...]
) -> None:
    successors = {index: [] for index in node_indices}
    indegree = {index: 0 for index in node_indices}
    for source, target in edges:
        successors[source].append(target)
        indegree[target] += 1

    ready = [index for index, degree in indegree.items() if degree == 0]
    visited = 0
    while ready:
        source = ready.pop()
        visited += 1
        for target in successors[source]:
            indegree[target] -= 1
            if indegree[target] == 0:
                ready.append(target)
    if visited != len(node_indices):
        raise ValueError("Evaluation graph contains a cycle")

