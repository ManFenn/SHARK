from __future__ import annotations

import ast
from difflib import SequenceMatcher
import json
from pathlib import Path
from typing import Any


def load_toolhop_records(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list) or not payload:
        raise ValueError("ToolHop dataset must be a non-empty JSON array")
    records = [adapt_toolhop_row(row) for row in payload]
    task_ids = [record["task_id"] for record in records]
    if len(task_ids) != len(set(task_ids)):
        raise ValueError("ToolHop task IDs are not unique")
    return records


def adapt_toolhop_row(row: dict[str, Any]) -> dict[str, Any]:
    required = {
        "id",
        "question",
        "answer",
        "answer_type",
        "domain",
        "sub_task",
        "functions",
        "tools",
    }
    missing = required - set(row)
    if missing:
        raise ValueError(f"ToolHop row is missing fields: {sorted(missing)}")
    sub_tasks = row["sub_task"]
    tools = row["tools"]
    functions = row["functions"]
    if not isinstance(sub_tasks, dict) or not isinstance(tools, dict):
        raise ValueError("ToolHop sub_task and tools fields must be objects")
    subtask_tool_keys = align_subtasks_to_tools(sub_tasks, tools)
    if not isinstance(functions, list) or len(functions) != len(tools):
        raise ValueError("ToolHop functions do not align with tools")

    source_by_sub_query: dict[str, str] = {}
    for (sub_query, contract), source in zip(
        tools.items(), functions, strict=True
    ):
        if not isinstance(contract, dict) or not isinstance(source, str):
            raise ValueError("ToolHop tool contract or function source is invalid")
        name = str(contract.get("name", ""))
        if not name:
            raise ValueError("ToolHop tool has no name")
        if function_name(source, expected=name) != name:
            raise ValueError(f"ToolHop schema/source mismatch for {name}")
        source_by_sub_query[str(sub_query)] = source

    contracts = []
    function_names = []
    signatures: dict[str, set[tuple[str, str]]] = {}
    for sub_query, tool_query in subtask_tool_keys:
        contract = tools[tool_query]
        source = source_by_sub_query[str(tool_query)]
        name = str(contract.get("name", ""))
        signature = (
            json.dumps(contract, sort_keys=True, separators=(",", ":")),
            source,
        )
        signatures.setdefault(name, set()).add(signature)
        normalized = dict(contract)
        normalized["sub_query"] = str(sub_query)
        contracts.append(normalized)
        function_names.append(name)

    return {
        "benchmark": "ToolHop",
        "task_id": f"toolhop_{row['id']}",
        "native_id": row["id"],
        "task_text": str(row["question"]),
        "answer": str(row["answer"]),
        "answer_type": str(row["answer_type"]),
        "domain": str(row["domain"]),
        "pipeline": function_names,
        "available_tools": contracts,
        "function_sources": list(functions),
        "sub_tasks": [
            {"query": str(query), "answer": str(answer)}
            for query, answer in sub_tasks.items()
        ],
        "same_name_variant_counts": {
            name: len(variants)
            for name, variants in sorted(signatures.items())
            if len(variants) > 1
        },
        "fuzzy_subtask_tool_alignments": [
            {"sub_task": sub_query, "tool_key": tool_query}
            for sub_query, tool_query in subtask_tool_keys
            if sub_query != tool_query
        ],
    }


def function_name(source: str, expected: str | None = None) -> str:
    tree = ast.parse(source)
    definitions = [
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    if expected is not None:
        if expected not in definitions:
            raise ValueError(
                f"ToolHop schema/source mismatch: source does not define {expected}"
            )
        return expected
    if len(definitions) != 1:
        raise ValueError(
            "ToolHop function source must define exactly one function when no "
            "expected schema name is supplied"
        )
    return definitions[0]


def align_subtasks_to_tools(
    sub_tasks: dict[str, Any], tools: dict[str, Any]
) -> list[tuple[str, str]]:
    if len(sub_tasks) != len(tools):
        raise ValueError("ToolHop sub-task and tool counts do not align")
    mapping = {key: key for key in sub_tasks if key in tools}
    missing = [key for key in sub_tasks if key not in mapping]
    extra = [key for key in tools if key not in set(mapping.values())]
    candidates = sorted(
        (
            SequenceMatcher(None, sub_query, tool_query).ratio(),
            sub_query,
            tool_query,
        )
        for sub_query in missing
        for tool_query in extra
    )
    for ratio, sub_query, tool_query in reversed(candidates):
        if sub_query in mapping or tool_query in mapping.values():
            continue
        if ratio < 0.5:
            raise ValueError(
                f"ToolHop sub-task/tool key similarity is too low: "
                f"{sub_query!r} vs {tool_query!r} ({ratio:.3f})"
            )
        mapping[sub_query] = tool_query
    if len(mapping) != len(sub_tasks):
        raise ValueError("ToolHop sub-task/tool keys could not be aligned one-to-one")
    return [(sub_query, mapping[sub_query]) for sub_query in sub_tasks]
