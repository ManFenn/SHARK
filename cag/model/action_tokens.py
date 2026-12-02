from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ActionTokenRegistry:
    skills: tuple[str, ...]
    tokens: tuple[str, ...]
    start_token: str = "<|action_plan_start|>"
    end_action: str = "<END_PIPELINE>"
    end_token: str = "<|action_plan_end|>"

    @classmethod
    def from_skills(cls, skills: list[str]) -> "ActionTokenRegistry":
        unique = tuple(sorted(set(skills) - {"end_conversation"}))
        tokens = tuple(f"<|action_{index:04d}|>" for index in range(len(unique)))
        return cls(skills=unique, tokens=tokens)

    def extend(self, skills: list[str]) -> "ActionTokenRegistry":
        """Append unseen skills without changing any existing action token."""

        unseen = sorted(set(skills) - set(self.skills) - {"end_conversation"})
        if not unseen:
            return self
        first_index = len(self.tokens)
        new_tokens = tuple(
            f"<|action_{index:04d}|>"
            for index in range(first_index, first_index + len(unseen))
        )
        return ActionTokenRegistry(
            skills=self.skills + tuple(unseen),
            tokens=self.tokens + new_tokens,
            start_token=self.start_token,
            end_action=self.end_action,
            end_token=self.end_token,
        )

    @property
    def actions(self) -> tuple[str, ...]:
        return self.skills + (self.end_action,)

    @property
    def additional_tokens(self) -> tuple[str, ...]:
        return (self.start_token,) + self.tokens + (self.end_token,)

    def token_for_action(self, action: str) -> str:
        if action == self.end_action:
            return self.end_token
        try:
            return self.tokens[self.skills.index(action)]
        except ValueError as error:
            raise KeyError(f"Unknown action: {action}") from error

    def action_index(self, action: str) -> int:
        return self.actions.index(action)

    def active_action_indices(self, active_skills: set[str]) -> tuple[int, ...]:
        unknown = active_skills - set(self.skills)
        if unknown:
            raise KeyError(f"Unknown active skills: {sorted(unknown)}")
        return tuple(
            index
            for index, action in enumerate(self.actions)
            if action in active_skills or action == self.end_action
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "skills": self.skills,
            "tokens": self.tokens,
            "start_token": self.start_token,
            "end_action": self.end_action,
            "end_token": self.end_token,
        }

    def save(self, path: Path) -> None:
        path.write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> "ActionTokenRegistry":
        payload = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            skills=tuple(payload["skills"]),
            tokens=tuple(payload["tokens"]),
            start_token=payload["start_token"],
            end_action=payload["end_action"],
            end_token=payload["end_token"],
        )
