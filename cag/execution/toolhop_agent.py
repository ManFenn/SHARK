from __future__ import annotations

import hashlib
import json
from typing import Any

from cag.execution.toolhop_runner import (
    deduplicate_tool_contracts,
    execute_tool_isolated,
    score_toolhop_answer,
    toolhop_user_prompt,
)
from cag.planning.eaglet_baseline import render_eaglet_guidance


def run_toolhop_record(
    client: Any,
    record: dict[str, Any],
    *,
    model: str,
    condition: str,
    guidance_pipeline: list[str] | None = None,
    guidance_text: str | None = None,
    eaglet_plan: str | None = None,
    max_turns: int,
    max_tokens: int,
    seed: int,
    enable_thinking: bool,
    temperature: float = 0.0,
) -> dict[str, Any]:
    if temperature < 0:
        raise ValueError("temperature must be non-negative")
    if condition == "oracle":
        pipeline = record["pipeline"]
    elif condition in {
        "acil",
        "self-plan",
        "rewoo",
        "gnn4taskplan",
        "structure-unordered",
        "structure-independent",
        "structure-shuffled",
    }:
        if guidance_pipeline is None:
            raise ValueError(f"Missing planner guidance for {record['task_id']}")
        pipeline = guidance_pipeline
    else:
        pipeline = None
    user_content = toolhop_user_prompt(
        record["task_text"],
        pipeline,
        guidance_mode=(
            "unordered" if condition == "structure-unordered" else "ordered"
        ),
    )
    if condition in {"awm", "tool-planner", "ace"}:
        if guidance_text is None:
            raise ValueError(f"Missing textual guidance for {record['task_id']}")
        if guidance_text:
            user_content += "\n\n" + guidance_text
    if condition == "eaglet":
        if eaglet_plan is None:
            raise ValueError(f"Missing EAGLET guidance for {record['task_id']}")
        if eaglet_plan:
            user_content += "\n" + render_eaglet_guidance(eaglet_plan)
    messages: list[dict[str, Any]] = []
    if condition == "react":
        messages.append(
            {
                "role": "system",
                "content": (
                    "You are a ReAct tool-use agent. Repeatedly reason from the "
                    "current task and observations, choose one concrete tool "
                    "action, inspect its observation, and revise the next action. "
                    "Do not call independent tools in parallel. Stop and provide "
                    "the final answer as soon as the task is solved."
                ),
            }
        )
    messages.append({"role": "user", "content": user_content})
    tools = [
        {"type": "function", "function": contract}
        for contract in deduplicate_tool_contracts(record["available_tools"])
    ]
    executed_pipeline: list[str] = []
    failed_calls = 0
    last_tool_content = None
    final_content = None
    error = None
    request_decode_seeds: list[int] = []
    usage = {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0}
    for turn_index in range(max_turns):
        try:
            request_seed = stable_decode_seed(
                seed, str(record["task_id"]), turn_index
            )
            request_decode_seeds.append(request_seed)
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                tools=tools,
                tool_choice="auto",
                temperature=temperature,
                seed=request_seed,
                max_tokens=max_tokens,
                extra_body={
                    "chat_template_kwargs": {
                        "enable_thinking": enable_thinking,
                    }
                },
            )
            usage["requests"] += 1
            response_usage = getattr(response, "usage", None)
            if response_usage is not None:
                usage["prompt_tokens"] += int(
                    getattr(response_usage, "prompt_tokens", 0) or 0
                )
                usage["completion_tokens"] += int(
                    getattr(response_usage, "completion_tokens", 0) or 0
                )
        except Exception as exception:
            error = f"{type(exception).__name__}: {exception}"
            break
        message = response.choices[0].message
        messages.append(message.model_dump(exclude_none=True))
        if not message.tool_calls:
            final_content = message.content
            break
        for call in message.tool_calls:
            name = str(call.function.name)
            executed_pipeline.append(name)
            try:
                arguments = json.loads(call.function.arguments)
                if not isinstance(arguments, dict):
                    raise ValueError("Tool arguments are not an object")
                result = execute_tool_isolated(
                    record["function_sources"], name, arguments
                )
            except Exception as exception:
                result = {
                    "status": "error",
                    "error": f"{type(exception).__name__}: {exception}",
                }
            failed_calls += result["status"] != "ok"
            last_tool_content = json.dumps(result, ensure_ascii=True)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": last_tool_content,
                }
            )
    correct = score_toolhop_answer(
        record["answer"], final_content, last_tool_content
    )
    return {
        "task_id": record["task_id"],
        "native_id": record["native_id"],
        "condition": condition,
        "model": model,
        "oracle_pipeline": record["pipeline"],
        "executed_pipeline": executed_pipeline,
        "environment_interactions": len(executed_pipeline),
        "answer": record["answer"],
        "final_content": final_content,
        "answer_correct": correct,
        "failed_tool_calls": failed_calls,
        "turns": sum(message["role"] == "assistant" for message in messages),
        "error": error,
        "enable_thinking": enable_thinking,
        "temperature": temperature,
        "decode_seed": seed,
        "request_decode_seeds": request_decode_seeds,
        "request_count": usage["requests"],
        "prompt_tokens": usage["prompt_tokens"],
        "completion_tokens": usage["completion_tokens"],
        "usage": usage,
        "guidance_text": (
            guidance_text if condition in {"awm", "tool-planner", "ace"} else None
        ),
        "agent_framework": (
            "native-function-calling-react" if condition == "react" else "native"
        ),
        "eaglet_plan": eaglet_plan if condition == "eaglet" else None,
        "messages": messages,
    }


def stable_decode_seed(base_seed: int, task_id: str, request_index: int) -> int:
    if not 0 <= base_seed <= 0x7FFFFFFF:
        raise ValueError("base_seed must be in [0, 2147483647]")
    if request_index < 0:
        raise ValueError("request_index must be non-negative")
    digest = hashlib.sha256(
        f"{base_seed}:{task_id}:{request_index}".encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF
