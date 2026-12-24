from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from typing import Any, Literal

from cag.data.trajectory_mining import canonicalize_pipeline, extract_tool_calls
from cag.data.toolsandbox_adapter import load_toolsandbox_scenarios


class ToolSandboxRunError(RuntimeError):
    def __init__(self, cause: Exception, partial_result: dict[str, Any]) -> None:
        super().__init__(f"{type(cause).__name__}: {cause}")
        self.cause = cause
        self.partial_result = partial_result


class RoleLoopGuard:
    def __init__(self, max_responses: int = 64, max_stalled: int = 2) -> None:
        if max_responses <= 0 or max_stalled <= 0:
            raise ValueError("Role-loop guard limits must be positive")
        self.max_responses = max_responses
        self.max_stalled = max_stalled
        self.response_count = 0
        self.stalled_count = 0

    def record(self, before: int, after: int, *, initialization: bool) -> None:
        self.response_count += 1
        if self.response_count > self.max_responses:
            raise RuntimeError(
                f"ToolSandbox role-response cap exceeded: {self.max_responses}"
            )
        if initialization:
            return
        self.stalled_count = self.stalled_count + 1 if after <= before else 0
        if self.stalled_count >= self.max_stalled:
            raise RuntimeError(
                "ToolSandbox role loop made no message progress for "
                f"{self.stalled_count} consecutive responses"
            )


def install_toolsandbox_compatibility_shims() -> None:
    try:
        import langchain_core.pydantic_v1  # noqa: F401
    except ModuleNotFoundError:
        import pydantic.v1 as pydantic_v1

        sys.modules["langchain_core.pydantic_v1"] = pydantic_v1


def run_toolsandbox_scenario(
    task_id: str,
    model_name: str,
    base_url: str,
    output_directory: Path,
    guidance: str | None = None,
    seed: int = 0,
    user_mode: Literal["auto", "deterministic-end", "model"] = "deterministic-end",
    scenario_name: str | None = None,
    temperature: float = 0.0,
    decode_seed: int | None = None,
    max_role_responses: int = 64,
) -> dict[str, Any]:
    import httpx
    from openai import OpenAI
    install_toolsandbox_compatibility_shims()
    from tool_sandbox.common.execution_context import RoleType, get_current_context
    from tool_sandbox.common.message_conversion import Message
    from tool_sandbox.roles.base_role import BaseRole
    from tool_sandbox.roles.execution_environment import ExecutionEnvironment
    from tool_sandbox.roles.openai_api_agent import OpenAIAPIAgent
    from tool_sandbox.roles.openai_api_user import OpenAIAPIUser

    request_decode_seeds: list[int] = []
    request_latencies_seconds: list[float] = []
    prompt_tokens = 0
    completion_tokens = 0
    empty_response_terminations = 0
    role_guard = RoleLoopGuard(max_responses=max_role_responses)

    def guarded_respond(
        callback: Any, ending_index: int | None = None
    ) -> None:
        before = get_current_context().max_sandbox_message_index
        callback()
        after = get_current_context().max_sandbox_message_index
        role_guard.record(
            before, after, initialization=ending_index is not None
        )

    class GuidedAgent(OpenAIAPIAgent):
        def __init__(self) -> None:
            self.model_name = model_name
            self.openai_client = OpenAI(
                api_key="EMPTY",
                base_url=base_url,
                http_client=httpx.Client(trust_env=False),
            )
            self.request_index = 0

        def respond(self, ending_index: int | None = None) -> None:
            nonlocal empty_response_terminations
            before = get_current_context().max_sandbox_message_index
            super(GuidedAgent, self).respond(ending_index)
            after = get_current_context().max_sandbox_message_index
            if ending_index is None and after <= before:
                self.add_messages(
                    [
                        Message(
                            sender=RoleType.AGENT,
                            recipient=RoleType.USER,
                            content="",
                        )
                    ]
                )
                empty_response_terminations += 1
                after = get_current_context().max_sandbox_message_index
            role_guard.record(
                before, after, initialization=ending_index is not None
            )

        def model_inference(self, openai_messages: Any, openai_tools: Any) -> Any:
            nonlocal prompt_tokens, completion_tokens
            messages = copy.deepcopy(openai_messages)
            if guidance:
                _append_guidance(messages, guidance)
            request_kwargs: dict[str, Any] = {
                "model": self.model_name,
                "messages": messages,
                "tools": openai_tools,
                "temperature": temperature,
                "parallel_tool_calls": False,
            }
            if decode_seed is not None:
                request_seed = stable_decode_seed(
                    decode_seed, task_id, self.request_index
                )
                request_decode_seeds.append(request_seed)
                request_kwargs["extra_body"] = {"seed": request_seed}
            self.request_index += 1
            started = time.perf_counter()
            completion = create_chat_completion(
                self.openai_client.chat.completions, **request_kwargs
            )
            request_latencies_seconds.append(time.perf_counter() - started)
            usage = getattr(completion, "usage", None)
            if usage is not None:
                prompt_tokens += int(getattr(usage, "prompt_tokens", 0) or 0)
                completion_tokens += int(
                    getattr(usage, "completion_tokens", 0) or 0
                )
            return sanitize_openai_tool_call_ids(completion)

    class LocalUser(OpenAIAPIUser):
        def __init__(self) -> None:
            self.model_name = model_name
            self.openai_client = OpenAI(
                api_key="EMPTY",
                base_url=base_url,
                http_client=httpx.Client(trust_env=False),
            )

        def respond(self, ending_index: int | None = None) -> None:
            guarded_respond(
                lambda: super(LocalUser, self).respond(ending_index),
                ending_index,
            )

        def model_inference(self, openai_messages: Any, openai_tools: Any) -> Any:
            return sanitize_openai_tool_call_ids(
                create_chat_completion(
                    self.openai_client.chat.completions,
                    model=self.model_name,
                    messages=openai_messages,
                    tools=openai_tools,
                    temperature=0,
                    parallel_tool_calls=False,
                )
            )

    class DeterministicEndingUser(BaseRole):
        role_type = RoleType.USER

        def respond(self, ending_index: int | None = None) -> None:
            before = get_current_context().max_sandbox_message_index
            messages = self.get_messages(ending_index=ending_index)
            self.messages_validation(messages)
            if messages[-1].sender == RoleType.SYSTEM:
                return
            if messages[-1].sender != RoleType.AGENT:
                raise ValueError(
                    "Deterministic user only supports a final agent response"
                )
            self.add_messages(
                [
                    Message(
                        sender=RoleType.USER,
                        recipient=RoleType.EXECUTION_ENVIRONMENT,
                        content="end_conversation()",
                    )
                ]
            )
            role_guard.record(
                before,
                get_current_context().max_sandbox_message_index,
                initialization=ending_index is not None,
            )

    class GuardedExecutionEnvironment(ExecutionEnvironment):
        def respond(self, ending_index: int | None = None) -> None:
            guarded_respond(
                lambda: super(GuardedExecutionEnvironment, self).respond(
                    ending_index
                ),
                ending_index,
            )

    scenarios = load_toolsandbox_scenarios(seed=seed)
    scenario = scenarios[task_id]
    category_names = {category.name for category in scenario.categories}
    resolved_user_mode = (
        "deterministic-end"
        if user_mode == "auto" and "SINGLE_USER_TURN" in category_names
        else "model"
        if user_mode == "auto"
        else user_mode
    )
    if (
        resolved_user_mode == "deterministic-end"
        and "SINGLE_USER_TURN" not in category_names
    ):
        raise ValueError(
            "deterministic-end user mode requires a SINGLE_USER_TURN scenario"
        )
    user = (
        DeterministicEndingUser()
        if resolved_user_mode == "deterministic-end"
        else LocalUser()
    )
    resolved_scenario_name = scenario_name or task_id
    scenario_started = time.perf_counter()
    try:
        result = scenario.play_and_evaluate(
            roles={
                RoleType.AGENT: GuidedAgent(),
                RoleType.USER: user,
                RoleType.EXECUTION_ENVIRONMENT: GuardedExecutionEnvironment(),
            },
            output_directory=output_directory,
            scenario_name=resolved_scenario_name,
        )
    except Exception as error:
        raise ToolSandboxRunError(
            error,
            {
                "user_mode": resolved_user_mode,
                "requested_user_mode": user_mode,
                "scenario_name": resolved_scenario_name,
                "temperature": temperature,
                "environment_seed": seed,
                "decode_seed": decode_seed,
                "request_decode_seeds": request_decode_seeds,
                "request_count": len(request_latencies_seconds),
                "role_response_count": role_guard.response_count,
                "empty_response_terminations": empty_response_terminations,
                "request_latencies_seconds": request_latencies_seconds,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "inference_seconds": sum(request_latencies_seconds),
                "total_seconds": time.perf_counter() - scenario_started,
                "partial_execution": True,
            },
        ) from error
    evaluation = result.evaluation_result
    conversation_path = (
        output_directory
        / "trajectories"
        / resolved_scenario_name
        / "conversation.json"
    )
    execution_trace = (
        summarize_execution_trace(
            json.loads(conversation_path.read_text(encoding="utf-8"))
        )
        if conversation_path.exists()
        else summarize_execution_trace([])
    )
    return {
        "task_id": task_id,
        "similarity": evaluation.similarity,
        "milestone_similarity": evaluation.milestone_similarity,
        "minefield_similarity": evaluation.minefield_similarity,
        "turn_count": evaluation.turn_count,
        "milestone_mapping": dict(evaluation.milestone_mapping),
        "minefield_mapping": dict(evaluation.minefield_mapping),
        "user_mode": resolved_user_mode,
        "requested_user_mode": user_mode,
        "scenario_name": resolved_scenario_name,
        "temperature": temperature,
        "environment_seed": seed,
        "decode_seed": decode_seed,
        "request_decode_seeds": request_decode_seeds,
        "request_count": len(request_latencies_seconds),
        "role_response_count": role_guard.response_count,
        "empty_response_terminations": empty_response_terminations,
        "request_latencies_seconds": request_latencies_seconds,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "inference_seconds": sum(request_latencies_seconds),
        "total_seconds": time.perf_counter() - scenario_started,
        "conversation_path": str(conversation_path),
        **execution_trace,
    }


def _append_guidance(messages: list[dict[str, Any]], guidance: str) -> None:
    for message in reversed(messages):
        if message.get("role") == "user" and isinstance(message.get("content"), str):
            message["content"] = message["content"].rstrip() + "\n\n" + guidance
            return
    raise ValueError("No user task message found for guidance injection")


def sanitize_openai_tool_call_ids(completion: Any) -> Any:
    """Make provider call IDs safe for ToolSandbox's Python execution bridge."""

    choices = getattr(completion, "choices", None) or []
    if not choices:
        return completion
    message = getattr(choices[0], "message", None)
    calls = getattr(message, "tool_calls", None) or []
    used: set[str] = set()
    for index, call in enumerate(calls):
        raw_id = str(getattr(call, "id", "") or "")
        safe_id = re.sub(r"[^A-Za-z0-9_]", "_", raw_id)
        if not safe_id or not re.match(r"^[A-Za-z_]", safe_id):
            safe_id = f"call_{safe_id}"
        base_id = safe_id
        suffix = 1
        while safe_id in used:
            safe_id = f"{base_id}_{suffix}"
            suffix += 1
        call.id = safe_id
        used.add(safe_id)
    return completion


def create_chat_completion(completions: Any, **request_kwargs: Any) -> Any:
    """Retry without a client-unsupported parallel tool-call option."""

    try:
        return completions.create(**request_kwargs)
    except TypeError as exc:
        if (
            "unexpected keyword argument 'parallel_tool_calls'" not in str(exc)
            or "parallel_tool_calls" not in request_kwargs
        ):
            raise
        compatible_kwargs = dict(request_kwargs)
        compatible_kwargs.pop("parallel_tool_calls")
        return completions.create(**compatible_kwargs)


def summarize_execution_trace(messages: list[dict[str, Any]]) -> dict[str, Any]:
    calls = extract_tool_calls(messages, include_outcomes=True)
    calls = [call for call in calls if call["name"] != "end_conversation"]
    attempted = [str(call["name"]) for call in calls if call["name"]]
    successful = [
        str(call["name"])
        for call in calls
        if call["name"] and call["succeeded"] is True
    ]
    return {
        "executed_tool_calls": calls,
        "executed_raw_pipeline": attempted,
        "executed_successful_pipeline": successful,
        "executed_pipeline": canonicalize_pipeline(successful),
        "failed_tool_calls": [call for call in calls if call["succeeded"] is False],
        "failed_tool_call_count": sum(
            call["succeeded"] is False for call in calls
        ),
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
