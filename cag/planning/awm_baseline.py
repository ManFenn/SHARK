from __future__ import annotations

import re
from typing import Any, Sequence


AWM_INDUCTION_INSTRUCTION = """Given a list of tool-use tasks, extract common workflows that can be reused to solve future tasks.
Each example contains a natural-language query and a successful sequence of tool calls. Find repetitive subsequences across tasks and express each as a reusable workflow.
Each workflow must be a commonly useful subroutine with at least two steps. Do not generate overlapping or near-duplicate workflows. Replace task-specific arguments with descriptive variables, but keep tool names invariant.
Cover as many examples as possible without inventing tools or steps that are absent from the examples.

Use exactly this format for every workflow:
## workflow_name
One sentence describing when the workflow applies.
1. tool_name(argument_role)
2. next_tool_name(argument_role)
"""


def build_awm_induction_prompt(
    examples: Sequence[dict[str, Any]],
    *,
    active_tools: Sequence[str] | None = None,
) -> list[dict[str, str]]:
    if not examples:
        raise ValueError("AWM induction requires at least one training example")
    blocks: list[str] = []
    for index, example in enumerate(examples, start=1):
        task = str(example["task"]).strip()
        pipeline = [str(tool).strip() for tool in example["pipeline"]]
        if not task or not pipeline or any(not tool for tool in pipeline):
            raise ValueError(f"Invalid AWM training example at index {index}")
        actions = "\n".join(
            f"{step}. {tool}" for step, tool in enumerate(pipeline, start=1)
        )
        blocks.append(f"## Query {index}: {task}\nSuccessful actions:\n{actions}")
    sections = [AWM_INDUCTION_INSTRUCTION]
    if active_tools is not None:
        tools = sorted(set(map(str, active_tools)))
        if not tools:
            raise ValueError("AWM active tool list must not be empty")
        sections.append("## Active Tools\n" + "\n".join(f"- {tool}" for tool in tools))
    sections.extend(["## Concrete Examples", *blocks, "## Summary Workflows"])
    user = "\n\n".join(sections)
    return [{"role": "user", "content": user}]


def build_continual_awm_induction_prompt(
    examples: Sequence[dict[str, Any]],
    *,
    active_tools: Sequence[str],
    previous_workflows: str | None = None,
) -> list[dict[str, str]]:
    tools = sorted(set(map(str, active_tools)))
    if not tools:
        raise ValueError("Continual AWM requires active tools")
    base = build_awm_induction_prompt(examples)[0]["content"]
    previous = (
        validate_awm_workflows(previous_workflows)
        if previous_workflows is not None
        else "<none; initialize memory from the new examples>"
    )
    instruction = (
        "Refresh a continual workflow memory using only the previous compressed "
        "memory and this phase's new successful examples. Return the complete "
        "replacement memory, preserving still-useful workflows, merging duplicates, "
        "and adding new reusable multi-step workflows. Do not mention or use any "
        "tool outside the active-tool list. Do not copy the example section."
    )
    user = "\n\n".join(
        [
            instruction,
            "## Active Tools\n" + "\n".join(f"- {tool}" for tool in tools),
            "## Previous Compressed Memory\n" + previous,
            "## New Phase Evidence\n" + base,
            "## Complete Refreshed Workflows",
        ]
    )
    return [{"role": "user", "content": user}]


def build_awm_repair_prompt(
    messages: Sequence[dict[str, str]], validation_error: str
) -> list[dict[str, str]]:
    if len(messages) != 1 or messages[0].get("role") != "user":
        raise ValueError("AWM repair expects one user induction message")
    error = validation_error.strip()
    if not error:
        raise ValueError("AWM repair requires a validation error")
    repair = (
        "## Validation Repair\n"
        f"The previous completion was rejected: {error}\n"
        "Generate the complete replacement memory again. Every numbered action "
        "must copy one tool name exactly, character for character, from the Active "
        "Tools list above. Return workflows only."
    )
    return [
        {
            "role": "user",
            "content": messages[0]["content"].rstrip() + "\n\n" + repair,
        }
    ]


def validate_awm_workflows(content: str) -> str:
    normalized = content.strip()
    if not normalized:
        raise ValueError("AWM induction produced no workflow headings")
    blocks: list[list[str]] = []
    current: list[str] = []
    for line in normalized.splitlines():
        stripped = line.rstrip()
        heading = re.match(
            r"^\s*#{2,4}\s+(?:\d+[.)]\s*)?(.+?)\s*$", stripped
        )
        if heading:
            if current:
                blocks.append(current)
            current = [f"## {heading.group(1)}"]
        elif current:
            current.append(stripped)
    if current:
        blocks.append(current)
    filtered = [
        block
        for block in blocks
        if block[0].lower() != "## workflow_name"
        and "tool_name(argument_role)" not in "\n".join(block)
        and sum(
            re.match(r"^\s*\d+[.)]\s+", line) is not None
            for line in block
        )
        >= 2
    ]
    if not filtered:
        raise ValueError("AWM induction produced no valid multi-step workflows")
    cleaned = "\n\n".join("\n".join(block).strip() for block in filtered)
    return cleaned


def validate_awm_induction_completion(
    content: str, finish_reason: str | None
) -> str:
    if finish_reason == "length":
        raise ValueError("AWM induction was truncated at the completion-token cap")
    if finish_reason not in (None, "stop"):
        raise ValueError(f"AWM induction ended unexpectedly: {finish_reason}")
    return validate_awm_workflows(content)


def render_awm_memory(workflows: str) -> str:
    workflows = validate_awm_workflows(workflows)
    return (
        "<AGENT_WORKFLOW_MEMORY>\n"
        "Reusable workflows induced only from successful training tasks follow. "
        "Use them as non-binding memory: select relevant workflows, ground all "
        "arguments from the current task and observations, and repair or skip "
        "steps when the current state differs.\n\n"
        f"{workflows}\n"
        "</AGENT_WORKFLOW_MEMORY>"
    )


def validate_awm_tool_names(
    workflows: str, active_tools: Sequence[str]
) -> tuple[str, ...]:
    cleaned = validate_awm_workflows(workflows)
    active = set(map(str, active_tools))
    used = []
    for line in cleaned.splitlines():
        match = re.match(r"^\s*\d+[.)]\s+([A-Za-z0-9_.-]+)", line)
        if match:
            used.append(match.group(1))
    if not used:
        raise ValueError("AWM memory has no parseable workflow tools")
    unknown = set(used) - active
    if unknown:
        raise ValueError(f"AWM memory invented inactive tools: {sorted(unknown)}")
    return tuple(used)
