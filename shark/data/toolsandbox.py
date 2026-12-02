from __future__ import annotations

import json
import random
import copy
from collections.abc import Iterable
from contextlib import contextmanager
from datetime import datetime
from functools import partial
from typing import Any, Literal

from shark.data.records import DatasetRecord, EvaluationGraph, EvaluationNode

Variant = Literal["base", "all-tools", "all"]
DEFAULT_REFERENCE_TIME = datetime(2024, 1, 15, 12, 0, 0)

TOOL_OPERATIONAL_NOTES: dict[str, tuple[str, ...]] = {
    "search_holiday": (
        "Requires wifi to be enabled; inspect and repair wifi state when unknown.",
    ),
    "send_message_with_phone_number": (
        "Requires cellular service to be enabled; inspect and repair cellular state when unknown.",
    ),
    "get_current_location": (
        "Requires location service to be enabled; inspect and repair location state when unknown.",
    ),
    "set_wifi_status": (
        "Turning wifi on requires low battery mode to be off.",
    ),
    "set_cellular_service_status": (
        "Turning cellular service on requires low battery mode to be off.",
    ),
    "set_location_service_status": (
        "Turning location service on requires low battery mode to be off.",
    ),
    "set_low_battery_mode_status": (
        "Turning low battery mode on automatically disables wifi, cellular, and location services.",
    ),
}


def load_toolsandbox_tool_contracts(
    seed: int = 0,
    reference_time: datetime = DEFAULT_REFERENCE_TIME,
) -> dict[str, dict[str, Any]]:
    from tool_sandbox.common.execution_context import RoleType, set_current_context
    from tool_sandbox.common.tool_conversion import convert_to_openai_tools

    scenarios = load_toolsandbox_scenarios(seed, reference_time)
    scenario = next(
        scenario
        for name, scenario in sorted(scenarios.items())
        if name.endswith("_all_tools")
    )
    context = copy.deepcopy(scenario.starting_context)
    set_current_context(context)
    available = {
        name: tool
        for name, tool in context.get_available_tools(
            scrambling_allowed=False
        ).items()
        if RoleType.AGENT in getattr(tool, "visible_to", (RoleType.AGENT,))
    }
    schemas = convert_to_openai_tools(available)
    contracts = {
        schema["function"]["name"]: schema["function"] for schema in schemas
    }
    return _augment_operational_contracts(contracts)


def _augment_operational_contracts(
    contracts: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    augmented = copy.deepcopy(contracts)
    for name, notes in TOOL_OPERATIONAL_NOTES.items():
        if name in augmented:
            augmented[name]["operational_notes"] = notes
    return augmented


def load_toolsandbox_records(
    variant: Variant = "base",
    seed: int = 0,
    reference_time: datetime = DEFAULT_REFERENCE_TIME,
) -> list[DatasetRecord]:
    """Load ToolSandbox scenarios into deterministic benchmark-neutral records."""

    from tool_sandbox.common.execution_context import DatabaseNamespace, RoleType
    scenarios = load_toolsandbox_scenarios(seed, reference_time)
    selected = {
        name: scenario
        for name, scenario in scenarios.items()
        if _matches_variant(name, variant)
    }

    records: list[DatasetRecord] = []
    for name in sorted(selected):
        scenario = selected[name]
        context = scenario.starting_context
        first_user_index = context.first_user_sandbox_message_index
        sandbox = context.get_database(
            namespace=DatabaseNamespace.SANDBOX,
            get_all_history_snapshots=True,
            drop_sandbox_message_index=False,
        )
        task_rows = sandbox.filter(
            (sandbox["sandbox_message_index"] >= first_user_index)
            & (sandbox["sender"] == RoleType.USER)
            & (sandbox["recipient"] == RoleType.AGENT)
        ).to_dicts()
        task_text = "\n".join(str(row["content"]) for row in task_rows).strip()

        initial_state = {
            str(namespace): _json_safe_rows(
                context.get_database(
                    namespace=namespace,
                    sandbox_message_index=first_user_index,
                ).to_dicts()
            )
            for namespace in DatabaseNamespace
            if namespace != DatabaseNamespace.SANDBOX
        }
        displayed_tools = tuple(context.tool_allow_list or ())
        available_tools = tuple(sorted(set(displayed_tools)))
        task_family = _task_family(name)

        record = DatasetRecord(
            task_id=name,
            task_family=task_family,
            benchmark="ToolSandbox",
            task_text=task_text,
            available_tools=available_tools,
            displayed_tool_order=displayed_tools,
            categories=tuple(sorted(str(category) for category in scenario.categories)),
            initial_state=initial_state,
            milestones=_evaluation_graph(scenario.evaluation.milestone_matcher),
            minefields=_evaluation_graph(scenario.evaluation.minefield_matcher),
            metadata={
                "seed": seed,
                "reference_time": reference_time.isoformat(),
                "first_user_sandbox_message_index": first_user_index,
                "tool_augmentations": [
                    str(item) for item in context.tool_augmentation_list
                ],
            },
        )
        record.validate()
        records.append(record)
    return records


def load_toolsandbox_scenarios(
    seed: int = 0, reference_time: datetime = DEFAULT_REFERENCE_TIME
) -> dict[str, Any]:
    from tool_sandbox.common.tool_discovery import ToolBackend
    from tool_sandbox.scenarios import named_scenarios

    random.seed(seed)
    with _frozen_datetime(reference_time):
        return named_scenarios(preferred_tool_backend=ToolBackend.DEFAULT)


def _matches_variant(name: str, variant: Variant) -> bool:
    if variant == "all":
        return True
    if variant == "all-tools":
        return name.endswith("_all_tools")
    augmentation_markers = (
        "_3_distraction_tools",
        "_10_distraction_tools",
        "_all_tools",
    )
    return not any(marker in name for marker in augmentation_markers)


def _task_family(name: str) -> str:
    suffixes = (
        "_3_distraction_tools_tool_description_scrambled",
        "_3_distraction_tools_arg_description_scrambled",
        "_3_distraction_tools_arg_type_scrambled",
        "_3_distraction_tools_tool_name_scrambled",
        "_3_distraction_tools",
        "_10_distraction_tools",
        "_all_tools",
        "_alt",
        "_implicit",
    )
    family = name
    changed = True
    while changed:
        changed = False
        for suffix in suffixes:
            if family.endswith(suffix):
                family = family[: -len(suffix)]
                changed = True
                break
    return family


def _evaluation_graph(matcher: Any) -> EvaluationGraph:
    nodes = tuple(
        _evaluation_node(index, milestone)
        for index, milestone in enumerate(matcher.milestones)
    )
    return EvaluationGraph(nodes=nodes, edges=tuple(tuple(edge) for edge in matcher.edge_list))


def _evaluation_node(index: int, milestone: Any) -> EvaluationNode:
    constraint_types: list[str] = []
    namespaces: list[str] = []
    tool_hints: list[str] = []
    target_summaries: list[dict[str, Any]] = []

    for constraint in milestone.snapshot_constraints:
        constraint_types.append(_callable_name(constraint.snapshot_constraint))
        namespaces.append(str(constraint.database_namespace))
        target = constraint.target_dataframe
        if target is None:
            continue
        rows = _json_safe_rows(target.to_dicts())
        target_summaries.append(
            {
                "database_namespace": str(constraint.database_namespace),
                "columns": list(target.columns),
                "rows": rows,
                "reference_milestone_node_index": (
                    constraint.reference_milestone_node_index
                ),
            }
        )
        if "tool_trace" in target.columns:
            tool_hints.extend(_tool_names_from_rows(rows))

    return EvaluationNode(
        index=index,
        constraint_types=tuple(constraint_types),
        database_namespaces=tuple(namespaces),
        tool_hints=tuple(dict.fromkeys(tool_hints)),
        target_summaries=tuple(target_summaries),
    )


def _tool_names_from_rows(rows: Iterable[dict[str, Any]]) -> list[str]:
    names: list[str] = []
    for row in rows:
        trace = row.get("tool_trace")
        if not trace:
            continue
        try:
            payload = json.loads(trace) if isinstance(trace, str) else trace
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict) and isinstance(payload.get("tool_name"), str):
            names.append(payload["tool_name"])
    return names


def _json_safe_rows(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {key: _json_safe(value) for key, value in row.items()} for row in rows
    ]


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    return str(value)


def _callable_name(value: Any) -> str:
    if isinstance(value, partial):
        return f"partial({_callable_name(value.func)})"
    return str(getattr(value, "__name__", type(value).__name__))


@contextmanager
def _frozen_datetime(reference_time: datetime) -> Iterable[None]:
    """Freeze stdlib datetime while ToolSandbox constructs relative-time tasks."""

    import datetime as datetime_module

    real_datetime = datetime_module.datetime

    class FrozenDateTime(real_datetime):
        @classmethod
        def now(cls, tz: Any = None) -> FrozenDateTime:
            value = reference_time if tz is None else reference_time.replace(tzinfo=tz)
            return cls.fromtimestamp(value.timestamp(), tz=tz)

        @classmethod
        def today(cls) -> FrozenDateTime:
            return cls.fromtimestamp(reference_time.timestamp())

    datetime_module.datetime = FrozenDateTime
    try:
        yield
    finally:
        datetime_module.datetime = real_datetime
