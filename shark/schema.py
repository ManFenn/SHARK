from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Iterable


END_ACTION = "<END_PIPELINE>"
PLAN_START_TOKEN = "<|action_plan_start|>"
PLAN_END_TOKEN = "<|action_plan_end|>"


@dataclass(frozen=True)
class Task:
    task_id: str
    conversation_id: str
    turn_index: int
    task_text: str
    tools: tuple[dict[str, Any], ...]
    reference_pipeline: tuple[str, ...]

    @property
    def tool_names(self) -> tuple[str, ...]:
        return tuple(str(tool["name"]) for tool in self.tools)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Candidate:
    task_id: str
    pipeline: tuple[str, ...]
    proposal_index: int
    reward: float | None = None


@dataclass(frozen=True)
class CandidateOutcome:
    task_id: str
    proposal_index: int
    proposed_pipeline: tuple[str, ...]
    realized_pipeline: tuple[str, ...]
    reward: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Stage:
    index: int
    new_tools: tuple[str, ...]
    active_tools: tuple[str, ...]
    train_task_ids: tuple[str, ...]
    validation_task_ids: tuple[str, ...]
    test_task_ids: tuple[str, ...]


@dataclass(frozen=True)
class PrefixExample:
    task: Task
    prefix: tuple[str, ...]
    next_action: str


class ActionRegistry:
    """Append-only mapping from tool names to stable auxiliary identifiers."""

    def __init__(self) -> None:
        self._skills: list[str] = []
        self._tokens: list[str] = []

    @property
    def skills(self) -> tuple[str, ...]:
        return tuple(self._skills)

    @property
    def tokens(self) -> tuple[str, ...]:
        return tuple(self._tokens)

    @property
    def actions(self) -> tuple[str, ...]:
        return self.skills + (END_ACTION,)

    def extend(self, skills: Iterable[str]) -> tuple[str, ...]:
        unseen = sorted(set(skills) - set(self._skills) - {END_ACTION, "end_conversation"})
        for skill in unseen:
            self._skills.append(skill)
            self._tokens.append(f"<|action_{len(self._tokens):04d}|>")
        return tuple(unseen)

    def token_for(self, action: str) -> str:
        if action == END_ACTION:
            return PLAN_END_TOKEN
        try:
            return self._tokens[self._skills.index(action)]
        except ValueError as error:
            raise KeyError(f"Unknown action: {action}") from error

    def index(self, action: str) -> int:
        return self.actions.index(action)

    def active_indices(self, active_tools: Iterable[str]) -> tuple[int, ...]:
        active = set(active_tools)
        unknown = active - set(self._skills)
        if unknown:
            raise KeyError(f"Unknown active actions: {sorted(unknown)}")
        return tuple(
            index
            for index, action in enumerate(self.actions)
            if action == END_ACTION or action in active
        )

    def to_dict(self) -> dict[str, Any]:
        return {"skills": self.skills, "tokens": self.tokens}

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ActionRegistry":
        registry = cls()
        skills = list(value["skills"])
        tokens = list(value["tokens"])
        expected = [f"<|action_{index:04d}|>" for index in range(len(skills))]
        if len(set(skills)) != len(skills) or END_ACTION in skills or tokens != expected:
            raise ValueError("Invalid append-only action registry checkpoint")
        registry._skills = skills
        registry._tokens = tokens
        return registry
