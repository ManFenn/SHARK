from __future__ import annotations

from dataclasses import dataclass

from cag.data.schema import DatasetRecord, EvaluationGraph


@dataclass(frozen=True)
class OracleGuidance:
    """Oracle relevance plus benchmark-supported partial action order."""

    required_skills: tuple[str, ...]
    milestone_sequence: tuple[str, ...]
    unordered_required_skills: tuple[str, ...]
    terminal_skill: str | None

    def render(self) -> str:
        lines = [
            "<ACTION_GUIDANCE>",
            "Relevant skills: " + ", ".join(self.required_skills),
        ]
        if self.milestone_sequence:
            lines.append(
                "Milestone-supported partial sequence: "
                + " -> ".join(self.milestone_sequence)
            )
        if self.unordered_required_skills:
            lines.append(
                "Other required skills with unresolved order: "
                + ", ".join(self.unordered_required_skills)
            )
        lines.append(
            "Treat this as an execution guide: use observations to resolve arguments "
            "and any unspecified ordering."
        )
        lines.append("</ACTION_GUIDANCE>")
        return "\n".join(lines)


def derive_oracle_guidance(record: DatasetRecord) -> OracleGuidance:
    required = tuple(
        tool for tool in record.available_tools if tool != "end_conversation"
    )
    milestone_sequence = tuple(
        tool
        for tool in _ordered_tool_hints(record.milestones)
        if tool in required
    )
    ordered_set = set(milestone_sequence)
    unordered = tuple(tool for tool in required if tool not in ordered_set)
    terminal = "end_conversation" if "end_conversation" in record.available_tools else None
    return OracleGuidance(
        required_skills=required,
        milestone_sequence=milestone_sequence,
        unordered_required_skills=unordered,
        terminal_skill=terminal,
    )


def _ordered_tool_hints(graph: EvaluationGraph) -> list[str]:
    node_by_index = {node.index: node for node in graph.nodes}
    successors = {index: [] for index in node_by_index}
    indegree = {index: 0 for index in node_by_index}
    for source, target in graph.edges:
        successors[source].append(target)
        indegree[target] += 1

    ready = sorted(index for index, degree in indegree.items() if degree == 0)
    ordered: list[str] = []
    while ready:
        source = ready.pop(0)
        ordered.extend(node_by_index[source].tool_hints)
        for target in sorted(successors[source]):
            indegree[target] -= 1
            if indegree[target] == 0:
                ready.append(target)
                ready.sort()
    return list(dict.fromkeys(ordered))

