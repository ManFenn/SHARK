from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


MULTI_TURN_FUNC_DOC_FILE_MAPPING = {
    "GorillaFileSystem": "gorilla_file_system.json",
    "MathAPI": "math_api.json",
    "MessageAPI": "message_api.json",
    "TwitterAPI": "posting_api.json",
    "TicketAPI": "ticket_api.json",
    "TradingBot": "trading_bot.json",
    "TravelAPI": "travel_booking.json",
    "VehicleControlAPI": "vehicle_control.json",
    "WebSearchAPI": "web_search.json",
    "MemoryAPI_kv": "memory_kv.json",
    "MemoryAPI_vector": "memory_vector.json",
    "MemoryAPI_rec_sum": "memory_rec_sum.json",
}


@dataclass(frozen=True)
class BfclPipelineRecord:
    sample_id: str
    conversation_id: str
    category: str
    turn_index: int
    task_text: str
    available_tools: tuple[dict[str, Any], ...]
    pipeline: tuple[str, ...]
    missing_gold_tools: tuple[str, ...]
    unavailable_required_tools: tuple[str, ...]
    structure: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_bfcl_pipeline_records(
    data_dir: Path,
    category: str,
    *,
    first_turn_only: bool = False,
) -> list[BfclPipelineRecord]:
    questions = _records_by_id(data_dir / f"BFCL_v4_{category}.json")
    answers = _records_by_id(
        data_dir / "possible_answer" / f"BFCL_v4_{category}.json"
    )
    if questions.keys() != answers.keys():
        missing_answers = sorted(questions.keys() - answers.keys())
        missing_questions = sorted(answers.keys() - questions.keys())
        raise ValueError(
            "BFCL question/answer IDs differ: "
            f"missing_answers={missing_answers}, missing_questions={missing_questions}"
        )
    records: list[BfclPipelineRecord] = []
    for conversation_id, question in questions.items():
        ground_truth = answers[conversation_id]["ground_truth"]
        if category.startswith("multi_turn"):
            records.extend(
                _multi_turn_records(
                    data_dir,
                    category,
                    conversation_id,
                    question,
                    ground_truth,
                    first_turn_only=first_turn_only,
                )
            )
        else:
            records.append(
                _single_turn_record(category, conversation_id, question, ground_truth)
            )
    return records


def _single_turn_record(
    category: str,
    conversation_id: str,
    question: dict[str, Any],
    ground_truth: list[Any],
) -> BfclPipelineRecord:
    pipeline = tuple(_single_turn_call_name(call) for call in ground_truth)
    tools = tuple(question.get("function", ()))
    available_names = {tool["name"] for tool in tools}
    missing = tuple(action for action in pipeline if action not in available_names)
    return BfclPipelineRecord(
        sample_id=conversation_id,
        conversation_id=conversation_id,
        category=category,
        turn_index=0,
        task_text=_render_message_groups(question["question"]),
        available_tools=tools,
        pipeline=pipeline,
        missing_gold_tools=missing,
        unavailable_required_tools=(),
        structure="parallel" if "parallel" in category else "set",
    )


def _multi_turn_records(
    data_dir: Path,
    category: str,
    conversation_id: str,
    question: dict[str, Any],
    ground_truth: list[Any],
    *,
    first_turn_only: bool,
) -> list[BfclPipelineRecord]:
    message_groups = question["question"]
    if len(message_groups) != len(ground_truth):
        raise ValueError(
            f"Question/gold turn mismatch for {conversation_id}: "
            f"{len(message_groups)} != {len(ground_truth)}"
        )
    base_tools = _load_multi_turn_tools(data_dir, question["involved_classes"])
    excluded = set(question.get("excluded_function", ()))
    base_tools = tuple(tool for tool in base_tools if tool["name"] not in excluded)
    missed_by_turn = {
        int(turn) - 1: set(names)
        for turn, names in question.get("missed_function", {}).items()
    }
    records: list[BfclPipelineRecord] = []
    prefix: list[list[dict[str, Any]]] = []
    for turn_index, (messages, calls) in enumerate(
        zip(message_groups, ground_truth, strict=True)
    ):
        prefix.append(messages)
        if first_turn_only and turn_index > 0:
            break
        pipeline = tuple(_multi_turn_call_name(call) for call in calls)
        if not messages:
            continue
        missed = missed_by_turn.get(turn_index, set())
        tools = tuple(tool for tool in base_tools if tool["name"] not in missed)
        available_names = {tool["name"] for tool in tools}
        missing_gold = tuple(
            action for action in pipeline if action not in available_names
        )
        records.append(
            BfclPipelineRecord(
                sample_id=f"{conversation_id}:turn-{turn_index}",
                conversation_id=conversation_id,
                category=category,
                turn_index=turn_index,
                task_text=_render_message_groups(prefix),
                available_tools=tools,
                pipeline=pipeline,
                missing_gold_tools=missing_gold,
                unavailable_required_tools=tuple(sorted(missed)),
                structure="sequence",
            )
        )
    return records


def _load_multi_turn_tools(
    data_dir: Path, involved_classes: list[str]
) -> tuple[dict[str, Any], ...]:
    tools: list[dict[str, Any]] = []
    seen: set[str] = set()
    for class_name in involved_classes:
        try:
            filename = MULTI_TURN_FUNC_DOC_FILE_MAPPING[class_name]
        except KeyError as error:
            raise KeyError(f"Unknown BFCL involved class: {class_name}") from error
        for tool in _read_records(data_dir / "multi_turn_func_doc" / filename):
            name = tool["name"]
            if name in seen:
                raise ValueError(
                    f"Duplicate tool name {name!r} across {involved_classes}"
                )
            seen.add(name)
            tools.append(tool)
    return tuple(tools)


def _single_turn_call_name(call: Any) -> str:
    if not isinstance(call, dict) or len(call) != 1:
        raise ValueError(f"Expected one-name BFCL call object, got {call!r}")
    return str(next(iter(call)))


def _multi_turn_call_name(call: Any) -> str:
    if not isinstance(call, str):
        raise ValueError(f"Expected BFCL call string, got {call!r}")
    match = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*\(", call)
    if not match:
        raise ValueError(f"Cannot parse BFCL call name: {call!r}")
    return match.group(1)


def _render_message_groups(groups: list[list[dict[str, Any]]]) -> str:
    lines: list[str] = []
    for messages in groups:
        for message in messages:
            role = str(message.get("role", "user")).upper()
            lines.append(f"{role}: {message.get('content', '')}")
    return "\n".join(lines)


def _records_by_id(path: Path) -> dict[str, dict[str, Any]]:
    records = _read_records(path)
    by_id = {str(record["id"]): record for record in records}
    if len(by_id) != len(records):
        raise ValueError(f"Duplicate BFCL IDs in {path}")
    return by_id


def _read_records(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    try:
        values = [json.loads(text)]
    except json.JSONDecodeError:
        values = [json.loads(line) for line in text.splitlines() if line.strip()]
    records: list[dict[str, Any]] = []
    for value in values:
        records.extend(value if isinstance(value, list) else [value])
    if not all(isinstance(record, dict) for record in records):
        raise TypeError(f"Expected object records in {path}")
    return records
