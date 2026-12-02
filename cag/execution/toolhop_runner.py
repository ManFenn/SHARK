from __future__ import annotations

import ast
import builtins
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import io
import json
import multiprocessing as mp
import re
from typing import Any, Sequence

from cag.data.toolhop_adapter import function_name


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


def execute_tool_isolated(
    sources: Sequence[str],
    tool_name: str,
    arguments: dict[str, Any],
    *,
    timeout_seconds: float = 10.0,
) -> dict[str, Any]:
    if timeout_seconds <= 0.0:
        raise ValueError("timeout_seconds must be positive")
    selected = [
        source
        for source in sources
        if _defines_function(source, tool_name)
    ]
    if not selected:
        return {"status": "error", "error": f"Unknown tool: {tool_name}"}
    context = mp.get_context("spawn")
    queue = context.Queue(maxsize=1)
    process = context.Process(
        target=_execute_worker,
        args=(selected, tool_name, arguments, queue),
    )
    process.start()
    process.join(timeout_seconds)
    if process.is_alive():
        process.terminate()
        process.join(2.0)
        return {"status": "error", "error": "Tool execution timed out"}
    if queue.empty():
        return {
            "status": "error",
            "error": f"Tool process exited without a result ({process.exitcode})",
        }
    return queue.get()


def _execute_worker(
    sources: list[str],
    tool_name: str,
    arguments: dict[str, Any],
    queue: Any,
) -> None:
    try:
        try:
            import resource

            resource.setrlimit(resource.RLIMIT_CPU, (10, 10))
            memory = 1024 * 1024 * 1024
            resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
        except (ImportError, OSError, ValueError):
            pass
        namespace = {"__builtins__": _restricted_builtins()}
        stdout = io.StringIO()
        stderr = io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            for source in sources:
                exec(compile(source, "<toolhop-tool>", "exec"), namespace, namespace)
            result = namespace[tool_name](**arguments)
        queue.put(
            {
                "status": "ok",
                "result": _json_safe(result),
                "captured_stdout": stdout.getvalue()[-2000:],
                "captured_stderr": stderr.getvalue()[-2000:],
            }
        )
    except BaseException as error:
        queue.put(
            {
                "status": "error",
                "error": f"{type(error).__name__}: {error}",
            }
        )


def _restricted_builtins() -> dict[str, Any]:
    values = dict(vars(builtins))
    for name in ("compile", "eval", "exec", "input", "open"):
        values.pop(name, None)
    original_import = builtins.__import__

    def restricted_import(
        name: str,
        globals: Any = None,
        locals: Any = None,
        fromlist: Sequence[str] = (),
        level: int = 0,
    ) -> Any:
        root = name.split(".", 1)[0]
        if root not in SAFE_IMPORT_ROOTS:
            raise ImportError(f"ToolHop sandbox blocks import: {root}")
        return original_import(name, globals, locals, fromlist, level)

    values["__import__"] = restricted_import
    return values


def _defines_function(source: str, expected: str) -> bool:
    try:
        return function_name(source, expected=expected) == expected
    except ValueError:
        return False


def _json_safe(value: Any) -> Any:
    try:
        json.dumps(value)
        return value
    except (TypeError, ValueError):
        return repr(value)


def deduplicate_tool_contracts(
    contracts: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    last_by_name = {str(contract["name"]): contract for contract in contracts}
    emitted = set()
    result = []
    for contract in reversed(contracts):
        name = str(contract["name"])
        if name in emitted:
            continue
        emitted.add(name)
        selected = deepcopy(last_by_name[name])
        selected.pop("sub_query", None)
        result.append(selected)
    return list(reversed(result))


def render_pipeline_guidance(
    pipeline: Sequence[str], *, mode: str = "ordered"
) -> str:
    if mode == "unordered":
        return (
            "\n\n<ACTION_GUIDANCE>\n"
            "Predicted useful tools (unordered): "
            + ", ".join(map(str, pipeline))
            + "\nTreat this as a non-binding tool set. Determine call order from "
            "dependencies and observations, repair when a tool fails, and answer "
            "only after sufficient evidence.\n"
            "</ACTION_GUIDANCE>"
        )
    if mode != "ordered":
        raise ValueError(f"Unknown ToolHop guidance mode: {mode}")
    return (
        "\n\n<ACTION_GUIDANCE>\n"
        "Predicted global tool pipeline: "
        + " -> ".join(map(str, pipeline))
        + "\nTreat this as a non-binding plan. Ground arguments from observations, "
        "repair when a tool fails, and answer only after sufficient evidence.\n"
        "</ACTION_GUIDANCE>"
    )


def toolhop_user_prompt(
    question: str,
    pipeline: Sequence[str] | None = None,
    *,
    guidance_mode: str = "ordered",
) -> str:
    prompt = (
        "You will be asked a question with some tools, and should provide a short "
        "final answer. If the final answer is a date, use YYYY-MM-DD. If it is a "
        "name, use Firstname Lastname. If it contains a number, output digits, not "
        "words, with no leading zeros. Return the final answer as "
        "<answer>final answer here</answer>. Answer as short as possible.\n"
        f"Question: {question}"
    )
    if pipeline:
        prompt += render_pipeline_guidance(pipeline, mode=guidance_mode)
    return prompt


def score_toolhop_answer(
    expected: str,
    assistant_content: str | None,
    last_tool_content: str | None = None,
) -> bool:
    if assistant_content:
        candidate = assistant_content
        match = re.search(r"<answer>(.*?)</answer>", candidate, flags=re.DOTALL)
        if match:
            candidate = match.group(1)
        if _normalized(expected) == _normalized(candidate):
            return True
        if _literal_equal(expected, candidate):
            return True
    return bool(
        last_tool_content
        and _normalized(expected) in _normalized(last_tool_content)
    )


def _normalized(value: object) -> str:
    text = str(value).strip().replace(",", "").lower()
    return text[:-2] if text.endswith(".0") else text


def _literal_equal(left: str, right: str) -> bool:
    try:
        return ast.literal_eval(left.strip()) == ast.literal_eval(right.strip())
    except (ValueError, SyntaxError):
        return False
