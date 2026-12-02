from __future__ import annotations

import re
from typing import Any


def build_toolsandbox_synthesis_prompt(
    task: str,
    available_tools: list[str],
    successful_pipeline: list[str],
) -> list[dict[str, str]]:
    if not successful_pipeline:
        raise ValueError("successful_pipeline must not be empty")
    procedure = "\n".join(
        (
            f"Step {index}: use `{tool}` and ground its arguments from the task "
            "or prior observations."
        )
        for index, tool in enumerate(successful_pipeline, start=1)
    )
    return [
        {
            "role": "system",
            "content": (
                "Synthesize a reusable global plan for a tool-using agent. "
                "The plan should guide execution without assuming unobserved "
                "argument values. Use exact tool names from the registry."
            ),
        },
        {
            "role": "user",
            "content": (
                "Please generate a step-by-step global plan for this task:\n"
                f"<task>\n{task}\n</task>\n"
                "Available tools:\n"
                + ", ".join(available_tools)
                + "\nA verified successful abstract procedure is:\n"
                "<procedure>\n"
                + procedure
                + "\n</procedure>\n"
                "Return exactly two tagged sections. Explain how the procedure "
                "becomes robust guidance inside <think> and </think>. Put a "
                "numbered, reusable plan inside <plan> and </plan>. Do not use "
                "any other tags or text. Required format:\n"
                "<think>reasoning process here</think>\n"
                "<plan>Step 1: ...\nStep 2: ...</plan>"
            ),
        },
    ]


def build_toolhop_synthesis_prompt(
    task: str,
    available_tools: list[str],
    golden_trajectory: list[dict[str, str]],
) -> list[dict[str, str]]:
    if not golden_trajectory:
        raise ValueError("golden_trajectory must not be empty")
    trajectory = "\n".join(
        (
            f"Step {index}: tool=`{step['tool']}`\n"
            f"  subtask: {step['subtask']}\n"
            f"  observation: {step['observation']}"
        )
        for index, step in enumerate(golden_trajectory, start=1)
    )
    return [
        {
            "role": "system",
            "content": (
                "Synthesize a reusable global plan for a tool-using agent from "
                "a verified golden trajectory. The output plan must guide future "
                "execution without copying observed answers or assuming unobserved "
                "argument values. Use exact tool names from the registry."
            ),
        },
        {
            "role": "user",
            "content": (
                "Please generate a step-by-step global plan for this task:\n"
                f"<task>\n{task}\n</task>\n"
                "Available tools:\n"
                + ", ".join(available_tools)
                + "\nA verified golden abstract trajectory is:\n"
                "<trajectory>\n"
                + trajectory
                + "\n</trajectory>\n"
                "Infer reusable procedure and dependencies from the trajectory. "
                "Do not reveal or copy trajectory observations into the plan. "
                "Return exactly two tagged sections. Put the reasoning inside "
                "<think> and </think>, and a numbered plan inside <plan> and "
                "</plan>. Do not use any other tags or text. Required format:\n"
                "<think>reasoning process here</think>\n"
                "<plan>Step 1: ...\nStep 2: ...</plan>"
            ),
        },
    ]


def build_toolsandbox_planner_prompt(
    task: str,
    available_tools: list[str],
    *,
    include_thinking: bool = True,
) -> list[dict[str, str]]:
    output_contract = (
        "Return exactly <think>...</think> followed by <plan>...</plan>."
        if include_thinking
        else (
            "Return exactly one <plan>...</plan> section with concise numbered "
            "steps. Do not output a <think> section or tool arguments."
        )
    )
    return [
        {
            "role": "system",
            "content": (
                "Generate a reusable global plan for a tool-using agent. Use "
                "only exact tool names from the registry and do not invent "
                f"unobserved argument values. {output_contract}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"<task>\n{task}\n</task>\nAvailable tools:\n"
                + ", ".join(available_tools)
            ),
        },
    ]


def parse_eaglet_response(content: str) -> dict[str, str]:
    think = _extract_unique_tag(content, "think")
    plan = _extract_unique_tag(content, "plan")
    if not think:
        raise ValueError("EAGLET reasoning section is empty")
    if not plan:
        raise ValueError("EAGLET plan section is empty")
    if re.search(r"\bstep\s*\d+\b", plan, flags=re.IGNORECASE) is None:
        raise ValueError("EAGLET plan must contain numbered steps")
    return {"thinking": think, "plan": plan}


def parse_eaglet_synthesis_response(content: str) -> dict[str, str | bool]:
    try:
        parsed = parse_eaglet_response(content)
        return {**parsed, "source_format_valid": True}
    except ValueError as strict_error:
        plan = _extract_unique_tag(content, "plan")
        if not plan or not _has_numbered_plan(plan):
            raise strict_error
        plan = _canonicalize_numbered_plan(plan)
        prefix = content.split("<plan>", maxsplit=1)[0]
        for marker in (
            "<think>",
            "</think>",
            "<tool_call>",
            "</tool_call>",
            "<explanation>",
            "</explanation>",
        ):
            prefix = prefix.replace(marker, "")
        thinking = prefix.strip()
        if thinking.lower().startswith("reasoning process here"):
            thinking = thinking[len("reasoning process here") :].strip()
        return {
            "thinking": thinking,
            "plan": plan,
            "source_format_valid": False,
            "source_format_error": str(strict_error),
        }


def _has_numbered_plan(plan: str) -> bool:
    return bool(
        re.search(r"\bstep\s*\d+\b", plan, flags=re.IGNORECASE)
        or re.search(r"(?m)^\s*\d+[.)]\s+", plan)
    )


def _canonicalize_numbered_plan(plan: str) -> str:
    return re.sub(r"(?m)^\s*(\d+)[.)]\s+", r"Step \1: ", plan).strip()


def render_eaglet_guidance(plan: str) -> str:
    normalized = plan.strip()
    if not normalized:
        raise ValueError("plan must not be empty")
    return "\n".join(
        [
            "<EAGLET_GLOBAL_PLAN>",
            normalized,
            (
                "Treat this as non-binding global guidance. Use observations "
                "to ground arguments and repair, skip, or reorder steps when needed."
            ),
            "</EAGLET_GLOBAL_PLAN>",
        ]
    )


def extract_ordered_tools(plan: str, available_tools: list[str]) -> list[str]:
    occurrences: list[tuple[int, int, str]] = []
    for line_index, line in enumerate(plan.splitlines()):
        for tool in available_tools:
            match = re.search(
                rf"(?<![A-Za-z0-9_]){re.escape(tool)}(?![A-Za-z0-9_])",
                line,
            )
            if match is not None:
                occurrences.append((line_index, match.start(), tool))
    occurrences.sort()
    return [tool for _, _, tool in occurrences]


def detect_answer_leakage(
    plan: str,
    task_text: str,
    golden_trajectory: list[dict[str, str]],
    expected_answer: str,
) -> list[str]:
    normalized_plan = normalize_for_leakage(plan)
    normalized_task = normalize_for_leakage(task_text)
    candidates = [expected_answer]
    candidates.extend(step["observation"] for step in golden_trajectory)
    matches = []
    for candidate in candidates:
        normalized = normalize_for_leakage(candidate)
        if len(normalized) < 4 or normalized in normalized_task:
            continue
        if normalized in normalized_plan and normalized not in matches:
            matches.append(normalized)
    return matches


def normalize_for_leakage(value: object) -> str:
    return re.sub(r"\s+", " ", str(value).strip().lower())


def ordered_oracle_pipeline(row: dict[str, Any]) -> list[str]:
    ordered = [str(tool) for tool in row.get("oracle_milestone_sequence", ())]
    for tool in row.get("oracle_required_skills", ()):
        normalized = str(tool)
        if normalized not in ordered:
            ordered.append(normalized)
    if not ordered:
        raise ValueError(f"Oracle pipeline is empty for {row.get('task_id')}")
    return ordered


def _extract_unique_tag(content: str, tag: str) -> str:
    opening = f"<{tag}>"
    closing = f"</{tag}>"
    if content.count(opening) != 1 or content.count(closing) != 1:
        raise ValueError(f"Expected exactly one {opening}...{closing} section")
    start = content.index(opening) + len(opening)
    end = content.index(closing, start)
    if content.find(opening, start) >= 0 or end < start:
        raise ValueError(f"Malformed {tag} section")
    return content[start:end].strip()
