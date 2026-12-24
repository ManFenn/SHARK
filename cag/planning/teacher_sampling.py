from __future__ import annotations

import json
from typing import Any


def build_teacher_prompt(
    task: str,
    skills: list[str],
    contracts: dict[str, dict[str, Any]] | None = None,
    dependency_aware: bool = False,
) -> list[dict[str, str]]:
    skill_text = ", ".join(skills)
    contract_text = ""
    if contracts:
        selected = [contracts[skill] for skill in skills if skill in contracts]
        contract_text = "\nSkill contracts: " + json.dumps(
            selected,
            ensure_ascii=True,
            separators=(",", ":"),
        )
    planning_rule = ""
    if dependency_aware:
        planning_rule = (
            " Include skills needed to resolve references and relative time."
            " Include state inspection and repair skills for connectivity or"
            " permission preconditions, even when they are not the final goal."
        )
    return [
        {
            "role": "system",
            "content": (
                "Predict a minimal ordered skill pipeline before execution. "
                "Use only listed skill names, omit arguments, and return exactly "
                'one JSON object: {"pipeline": ["skill_a", "skill_b"]}.'
                + planning_rule
            ),
        },
        {
            "role": "user",
            "content": (
                f"Task: {task}\nAvailable skills: {skill_text}{contract_text}"
            ),
        },
    ]


def parse_teacher_pipeline(content: str, available_skills: set[str]) -> list[str]:
    stripped = content.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        stripped = "\n".join(lines[1:-1]).strip()
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start < 0 or end < start:
        raise ValueError("Teacher response does not contain a JSON object")
    payload: Any = json.loads(stripped[start : end + 1])
    pipeline = payload.get("pipeline") if isinstance(payload, dict) else None
    if not isinstance(pipeline, list) or not pipeline:
        raise ValueError("Teacher pipeline must be a non-empty list")
    if not all(isinstance(skill, str) for skill in pipeline):
        raise ValueError("Every pipeline item must be a skill name")
    unknown = set(pipeline) - available_skills
    if unknown:
        raise ValueError(f"Teacher emitted unknown skills: {sorted(unknown)}")
    return pipeline


def render_candidate_guidance(
    pipeline: list[str], style: str = "guarded"
) -> str:
    rendered_pipeline = " -> ".join(pipeline)
    if style in {"guarded", "guarded-stop", "guarded-reassess"}:
        instruction = (
            "Use observations to resolve arguments while following this pipeline. "
            "Omit optional arguments that are not grounded in the task or an "
            "observation. Never pass JSON null, the string null, or placeholders. "
            "Use tool names exactly as listed; never rename or pluralize them. "
            "Every tool-call argument must be a fully evaluated JSON literal; "
            "never put arithmetic or another expression inside tool-call JSON."
        )
        if style == "guarded-stop":
            instruction += (
                " Treat the pipeline order as a soft prior: skip a tool only when "
                "the latest observation proves it unnecessary, and stop immediately "
                "once the task is complete."
            )
        elif style == "guarded-reassess":
            instruction += (
                " After each tool response, reassess the next listed tool against "
                "the current state; if it is no longer applicable, continue with "
                "the next applicable listed tool."
            )
        label = "Predicted skill pipeline: "
    elif style == "guarded-soft":
        instruction = (
            "Treat this as a non-binding global plan. Follow the listed order when "
            "it remains applicable, but skip or reorder a step when the latest "
            "observation makes that necessary, and stop as soon as the task is "
            "complete. Resolve every argument from the task or an observation. Omit "
            "ungrounded optional arguments; never pass JSON null, the string null, "
            "or placeholders. Use tool names exactly as listed and fully evaluated "
            "JSON literals only."
        )
        label = "Predicted skill pipeline: "
    elif style == "full-plan-prior":
        instruction = (
            "This is a non-binding planning hypothesis and may be incomplete or "
            "wrong. Use it only as global context. Before each call, check the "
            "current task state and argument availability. Do not execute future "
            "tools early, repeat completed calls, or call a tool solely because it "
            "appears in this plan."
        )
        label = "Planner-proposed tool pipeline: "
    elif style == "toolhop-soft":
        instruction = (
            "Treat this as a non-binding plan. Ground arguments from observations, "
            "repair when a tool fails, and stop as soon as the task is complete."
        )
        label = "Predicted global tool pipeline: "
    elif style == "adaptive":
        instruction = (
            "Treat this as a non-binding global plan, not a script. Ground every "
            "call in the task and latest observation. Execute only the next "
            "applicable tool; skip, repeat, or reorder steps when the observed state "
            "requires it, and stop as soon as the task is complete. Omit ungrounded "
            "optional arguments and never invent null values or placeholders."
        )
        label = "Likely tool pipeline: "
    else:
        raise ValueError(f"Unknown candidate guidance style: {style}")
    return "\n".join(
        [
            "<ACTION_GUIDANCE>",
            label + rendered_pipeline,
            instruction,
            "</ACTION_GUIDANCE>",
        ]
    )


def add_diversity_context(
    messages: list[dict[str, str]],
    previous_pipelines: list[list[str]],
) -> list[dict[str, str]]:
    if not previous_pipelines:
        return [dict(message) for message in messages]
    diversified = [dict(message) for message in messages]
    prior = json.dumps(previous_pipelines, ensure_ascii=True)
    diversified[-1]["content"] += (
        "\nPreviously proposed pipelines: "
        + prior
        + "\nPropose a different valid pipeline if one exists. If no valid "
        "alternative exists, repeat the best pipeline."
    )
    return diversified


def add_outcome_context(
    messages: list[dict[str, str]],
    prior_outcomes: list[dict[str, Any]],
    *,
    max_outcomes: int = 16,
) -> list[dict[str, str]]:
    if max_outcomes <= 0:
        raise ValueError("max_outcomes must be positive")
    if not prior_outcomes:
        return [dict(message) for message in messages]
    summarized = []
    seen: set[tuple[str, ...]] = set()
    for outcome in reversed(prior_outcomes):
        pipeline = tuple(map(str, outcome.get("pipeline", ())))
        if not pipeline or pipeline in seen:
            continue
        seen.add(pipeline)
        summarized.append(
            {
                "pipeline": list(pipeline),
                "reward": float(outcome.get("similarity", 0.0) or 0.0),
            }
        )
        if len(summarized) >= max_outcomes:
            break
    if not summarized:
        return [dict(message) for message in messages]
    diversified = [dict(message) for message in messages]
    diversified[-1]["content"] += (
        "\nPreviously executed pipelines and target-executor rewards: "
        + json.dumps(list(reversed(summarized)), ensure_ascii=True)
        + "\nPrefer a new executable pipeline that repairs low-reward attempts. "
        "A high-reward pipeline may be repeated only when no useful alternative exists."
    )
    return diversified
