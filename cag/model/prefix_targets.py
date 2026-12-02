from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Sequence


@dataclass(frozen=True)
class PrefixTarget:
    prefix: tuple[str, ...]
    next_action_probabilities: dict[str, float]
    support_weight: float


def build_prefix_targets(
    pipelines: Sequence[Sequence[str]],
    weights: Iterable[float] | None = None,
    end_action: str = "<END_PIPELINE>",
) -> list[PrefixTarget]:
    if not pipelines:
        return []
    resolved_weights = list(weights) if weights is not None else [1.0] * len(pipelines)
    if len(resolved_weights) != len(pipelines):
        raise ValueError("Each pipeline must have one weight")
    if any(weight <= 0 for weight in resolved_weights):
        raise ValueError("Pipeline weights must be positive")

    next_counts: dict[tuple[str, ...], dict[str, float]] = defaultdict(
        lambda: defaultdict(float)
    )
    for pipeline, weight in zip(pipelines, resolved_weights, strict=True):
        sequence = tuple(pipeline)
        for index in range(len(sequence) + 1):
            prefix = sequence[:index]
            next_action = sequence[index] if index < len(sequence) else end_action
            next_counts[prefix][next_action] += weight

    targets: list[PrefixTarget] = []
    for prefix in sorted(next_counts, key=lambda item: (len(item), item)):
        counts = next_counts[prefix]
        total = sum(counts.values())
        targets.append(
            PrefixTarget(
                prefix=prefix,
                next_action_probabilities={
                    action: count / total for action, count in sorted(counts.items())
                },
                support_weight=total,
            )
        )
    return targets
