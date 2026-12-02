from __future__ import annotations

from copy import deepcopy
import hashlib
from typing import Any, Callable, Mapping, Sequence


FULL_PIPELINE_TEMPLATE = """<action_guidance>
Global function pipeline: {pipeline}
Treat this as a high-level plan. At each step, call only the next function(s) whose arguments are available, use tool responses for later arguments, and stop when the task is complete.
</action_guidance>"""

FIRST_ACTION_TEMPLATE = """<action_guidance>
Planner prior for the current user turn: {prior}
This is a non-binding prior, not an instruction. Use it only if appropriate and its arguments are available. After any tool response, reassess the task rather than repeating this prior.
</action_guidance>"""

FULL_PLAN_PRIOR_TEMPLATE = """<action_guidance>
Planner-proposed tool pipeline: {pipeline}
This is a non-binding planning hypothesis and may be incomplete or wrong. Use it only as global context. Before each call, check the current task state and argument availability. Do not execute future tools early, repeat completed calls, or call a tool solely because it appears in this plan.
</action_guidance>"""


def conversation_ids_from_pipelines(
    generated_pipelines: Mapping[str, Sequence[str]],
) -> list[str]:
    return sorted({sample_id.split(":turn-", 1)[0] for sample_id in generated_pipelines})


def select_conversation_ids(
    generated_pipelines: Mapping[str, Sequence[str]], count: int, seed: int
) -> list[str]:
    conversation_ids = conversation_ids_from_pipelines(generated_pipelines)
    if count <= 0 or count > len(conversation_ids):
        raise ValueError(
            f"count must be in [1, {len(conversation_ids)}], received {count}"
        )
    return sorted(
        conversation_ids,
        key=lambda conversation_id: hashlib.sha256(
            f"{seed}:{conversation_id}".encode("utf-8")
        ).hexdigest(),
    )[:count]


def format_action_guidance(
    pipeline: Sequence[str], render_mode: str = "full-pipeline"
) -> str:
    if render_mode == "full-pipeline":
        rendered_pipeline = " -> ".join(pipeline) if pipeline else "<END>"
        return FULL_PIPELINE_TEMPLATE.format(pipeline=rendered_pipeline)
    if render_mode in {"first-action", "stepwise-cursor"}:
        prior = (
            f"the first likely function is {pipeline[0]}"
            if pipeline
            else "no function call is expected"
        )
        return FIRST_ACTION_TEMPLATE.format(prior=prior)
    if render_mode == "full-plan-prior":
        rendered_pipeline = " -> ".join(pipeline) if pipeline else "<END>"
        return FULL_PLAN_PRIOR_TEMPLATE.format(pipeline=rendered_pipeline)
    raise ValueError(f"Unknown guidance render mode: {render_mode}")


def advance_pipeline_cursor(
    pipeline: Sequence[str], cursor: int, decoded_calls: Sequence[Any]
) -> int:
    if not 0 <= cursor <= len(pipeline):
        raise ValueError("cursor must point inside or immediately after the pipeline")
    for call in decoded_calls:
        function_name = decoded_function_name(call)
        remaining = list(pipeline[cursor:])
        if function_name in remaining:
            cursor += remaining.index(function_name) + 1
    return cursor


def advance_cursor_if_prefix_aligned(
    pipeline: Sequence[str], cursor: int, decoded_calls: Sequence[Any]
) -> tuple[int, bool]:
    if not 0 <= cursor <= len(pipeline):
        raise ValueError("cursor must point inside or immediately after the pipeline")
    function_names = [decoded_function_name(call) for call in decoded_calls]
    expected = list(pipeline[cursor : cursor + len(function_names)])
    if function_names != expected:
        return cursor, False
    return cursor + len(function_names), True


def decoded_function_name(call: Any) -> str:
    if isinstance(call, str):
        name = call.split("(", 1)[0].strip()
    elif isinstance(call, Mapping) and len(call) == 1:
        name = str(next(iter(call)))
    else:
        raise ValueError(f"Cannot extract function name from decoded call: {call!r}")
    return name.rsplit(".", 1)[-1]


def format_cursor_update(pipeline: Sequence[str], cursor: int) -> str:
    if not 0 <= cursor <= len(pipeline):
        raise ValueError("cursor must point inside or immediately after the pipeline")
    if cursor < len(pipeline):
        state = f"Next non-binding planned function: {pipeline[cursor]}"
    else:
        state = "No planned function remains. Stop if the current user turn is complete."
    return "\n".join(
        [
            "<plan_cursor>",
            state,
            "Reassess against the latest tool result; ignore this prior if inappropriate.",
            "</plan_cursor>",
        ]
    )


def append_cursor_system_message(
    messages: list[dict[str, Any]], pipeline: Sequence[str], cursor: int
) -> None:
    """Append plan state without modifying the preceding tool observation."""
    messages.append(
        {
            "role": "system",
            "content": format_cursor_update(pipeline, cursor),
        }
    )


def validate_cursor_prompt_boundary(
    format_prompt: Callable[[list[dict[str, Any]], list[dict[str, Any]]], str]
) -> None:
    observation = "CAG_TOOL_OBSERVATION_SENTINEL"
    cursor = format_cursor_update(["lookup", "book"], 1)
    prompt = format_prompt(
        [
            {"role": "assistant", "content": "<tool_call>lookup</tool_call>"},
            {"role": "tool", "name": "lookup", "content": observation},
            {"role": "system", "content": cursor},
        ],
        [{"name": "lookup", "description": "", "parameters": {}}],
    )
    tool_block = f"<tool_response>\n{observation}\n</tool_response>"
    cursor_block = f"<|im_start|>system\n{cursor}<|im_end|>"
    if tool_block not in prompt:
        raise AssertionError("Tool observation boundary changed in the Qwen prompt")
    if cursor_block not in prompt:
        raise AssertionError("Cursor is not rendered as a separate Qwen system message")
    if prompt.index(tool_block) >= prompt.index(cursor_block):
        raise AssertionError("Cursor must follow the completed tool-response block")


def reorder_tool_schemas(
    tools: Sequence[Mapping[str, Any]], pipeline: Sequence[str]
) -> list[dict[str, Any]]:
    first_rank: dict[str, int] = {}
    for action in pipeline:
        first_rank.setdefault(action, len(first_rank))
    available_names = {str(tool.get("name", "")) for tool in tools}
    missing = set(first_rank) - available_names
    if missing:
        raise KeyError(f"Planned tools are absent from schemas: {sorted(missing)}")
    return [
        deepcopy(tool)
        for _, tool in sorted(
            enumerate(tools),
            key=lambda item: (
                first_rank.get(str(item[1].get("name", "")), len(first_rank)),
                item[0],
            ),
        )
    ]


def inject_action_guidance(
    test_entry: Mapping[str, Any],
    generated_pipelines: Mapping[str, Sequence[str]],
    render_mode: str = "full-pipeline",
) -> dict[str, Any]:
    guided_entry = deepcopy(test_entry)
    conversation_id = str(guided_entry["id"])
    turns = guided_entry["question"]

    for turn_idx, messages in enumerate(turns):
        sample_id = f"{conversation_id}:turn-{turn_idx}"
        if sample_id not in generated_pipelines:
            raise KeyError(f"Missing locked pipeline for {sample_id}")
        guidance = format_action_guidance(
            generated_pipelines[sample_id], render_mode=render_mode
        )
        user_messages = [
            message
            for message in messages
            if message.get("role") == "user" and isinstance(message.get("content"), str)
        ]
        if not user_messages:
            raise ValueError(f"No user message available for {sample_id}")
        user_messages[-1]["content"] = (
            user_messages[-1]["content"].rstrip() + "\n\n" + guidance
        )

    return guided_entry


def inject_awm_memory(
    test_entry: Mapping[str, Any], rendered_memory: str
) -> dict[str, Any]:
    if "<AGENT_WORKFLOW_MEMORY>" not in rendered_memory:
        raise ValueError("AWM memory must use the validated memory wrapper")
    guided_entry = deepcopy(test_entry)
    for turn_idx, messages in enumerate(guided_entry["question"]):
        user_messages = [
            message
            for message in messages
            if message.get("role") == "user" and isinstance(message.get("content"), str)
        ]
        if not user_messages:
            raise ValueError(
                f"No user message available for {guided_entry['id']}:turn-{turn_idx}"
            )
        user_messages[-1]["content"] = (
            user_messages[-1]["content"].rstrip() + "\n\n" + rendered_memory
        )
    return guided_entry


def inject_text_guidance(
    test_entry: Mapping[str, Any], generated_guidance: Mapping[str, str]
) -> dict[str, Any]:
    guided_entry = deepcopy(test_entry)
    conversation_id = str(guided_entry["id"])
    for turn_idx, messages in enumerate(guided_entry["question"]):
        sample_id = f"{conversation_id}:turn-{turn_idx}"
        guidance = str(generated_guidance.get(sample_id, "")).strip()
        if not guidance:
            raise KeyError(f"Missing non-empty method guidance for {sample_id}")
        user_messages = [
            message
            for message in messages
            if message.get("role") == "user"
            and isinstance(message.get("content"), str)
        ]
        if not user_messages:
            raise ValueError(f"No user message available for {sample_id}")
        user_messages[-1]["content"] = (
            user_messages[-1]["content"].rstrip() + "\n\n" + guidance
        )
    return guided_entry


def validate_awm_turn_messages(messages: Sequence[Mapping[str, Any]]) -> None:
    user_contents = [
        message.get("content")
        for message in messages
        if message.get("role") == "user"
        and isinstance(message.get("content"), str)
    ]
    if not any(
        "<AGENT_WORKFLOW_MEMORY>" in content
        and "</AGENT_WORKFLOW_MEMORY>" in content
        for content in user_contents
    ):
        raise AssertionError("AWM memory injection validation failed")
