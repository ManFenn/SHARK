#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from typing import Any

from cag.data.toolhop_adapter import load_toolhop_records


BANNED_CALL_NAMES = {
    "__import__",
    "compile",
    "eval",
    "exec",
    "input",
    "open",
}
BANNED_ATTRIBUTE_ROOTS = {
    "aiohttp",
    "httpx",
    "os",
    "pathlib",
    "requests",
    "shutil",
    "socket",
    "subprocess",
    "urllib",
}
SAFE_IMPORT_ROOTS = {
    "babel",
    "base64",
    "binascii",
    "calendar",
    "cmath",
    "collections",
    "csv",
    "datetime",
    "dateutil",
    "decimal",
    "dicttoxml",
    "fractions",
    "functools",
    "holidays",
    "io",
    "itertools",
    "json",
    "locale",
    "math",
    "numbers",
    "numpy",
    "operator",
    "pytz",
    "re",
    "roman",
    "statistics",
    "string",
    "sympy",
    "textwrap",
    "time",
    "typing",
    "unicodedata",
    "xml",
    "zoneinfo",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-zero-unsafe", action="store_true")
    args = parser.parse_args()

    records = load_toolhop_records(args.dataset)
    audit = audit_records(records)
    audit.update(
        {
            "dataset": str(args.dataset.resolve()),
            "dataset_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(audit, sort_keys=True))
    if args.require_zero_unsafe and audit["unsafe_source_count"]:
        raise RuntimeError("ToolHop source audit found unsafe constructs")


def audit_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    global_tools: dict[str, set[str]] = defaultdict(set)
    unsafe = []
    node_counts: Counter[str] = Counter()
    imported_modules: Counter[str] = Counter()
    for record in records:
        for source in record["function_sources"]:
            digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
            tree = ast.parse(source)
            findings = source_findings(tree)
            imported_modules.update(import_roots(tree))
            if findings:
                unsafe.append(
                    {
                        "task_id": record["task_id"],
                        "function": _function_name(tree),
                        "source_sha256": digest,
                        "findings": findings,
                    }
                )
            for node in ast.walk(tree):
                node_counts[type(node).__name__] += 1
        for contract, source in zip(
            record["available_tools"], record["function_sources"], strict=True
        ):
            global_tools[str(contract["name"])].add(
                hashlib.sha256(source.encode("utf-8")).hexdigest()
            )
    conflict_counts = {
        name: len(digests)
        for name, digests in global_tools.items()
        if len(digests) > 1
    }
    hop_counts = Counter(len(record["pipeline"]) for record in records)
    unsafe_task_ids = sorted({row["task_id"] for row in unsafe})
    return {
        "protocol": "ToolHop static structure and Python AST audit; no source executed",
        "records": len(records),
        "function_sources": sum(len(record["function_sources"]) for record in records),
        "unique_tool_names": len(global_tools),
        "conflicting_reused_tool_name_count": len(conflict_counts),
        "largest_same_name_source_variant_counts": dict(
            sorted(
                conflict_counts.items(),
                key=lambda item: (-item[1], item[0]),
            )[:20]
        ),
        "tasks_with_same_name_variants": sum(
            bool(record.get("same_name_variant_counts")) for record in records
        ),
        "same_name_variant_occurrences": sum(
            len(record.get("same_name_variant_counts", {})) for record in records
        ),
        "tasks_with_fuzzy_subtask_tool_alignment": sum(
            bool(record.get("fuzzy_subtask_tool_alignments")) for record in records
        ),
        "fuzzy_subtask_tool_alignment_count": sum(
            len(record.get("fuzzy_subtask_tool_alignments", [])) for record in records
        ),
        "hop_distribution": {str(key): value for key, value in sorted(hop_counts.items())},
        "domains": len({record["domain"] for record in records}),
        "answer_types": dict(sorted(Counter(record["answer_type"] for record in records).items())),
        "unsafe_source_count": len(unsafe),
        "unsafe_task_count": len(unsafe_task_ids),
        "unsafe_task_ids": unsafe_task_ids,
        "safe_record_count": len(records) - len(unsafe_task_ids),
        "unsafe_sources": unsafe,
        "imported_modules": dict(sorted(imported_modules.items())),
        "safe_import_roots": sorted(SAFE_IMPORT_ROOTS),
        "ast_node_counts": dict(sorted(node_counts.items())),
    }


def source_findings(tree: ast.AST) -> list[str]:
    findings = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for root in import_roots(node):
                if root not in SAFE_IMPORT_ROOTS:
                    findings.add(f"UnsafeImport:{root}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in BANNED_CALL_NAMES:
                findings.add(f"Call:{node.func.id}")
            root = attribute_root(node.func)
            if root in BANNED_ATTRIBUTE_ROOTS:
                findings.add(f"CallRoot:{root}")
        elif isinstance(node, ast.Global):
            findings.add(type(node).__name__)
    return sorted(findings)


def import_roots(tree: ast.AST) -> list[str]:
    roots = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.extend(alias.name.split(".", 1)[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.append(node.module.split(".", 1)[0])
    return roots


def attribute_root(node: ast.AST) -> str | None:
    while isinstance(node, ast.Attribute):
        node = node.value
    return node.id if isinstance(node, ast.Name) else None


def _function_name(tree: ast.AST) -> str:
    for node in getattr(tree, "body", []):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return node.name
    return "unknown"


if __name__ == "__main__":
    main()
