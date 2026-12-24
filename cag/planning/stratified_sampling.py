from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np


ForcedRoots = Mapping[int, int]


def balance_heuristic_plan_weights(
    sampled_roots: Sequence[Sequence[int]],
    incumbent_root_probabilities: Sequence[Mapping[int, float]],
    proposal_components: Sequence[ForcedRoots],
) -> tuple[np.ndarray, dict[str, float | int]]:
    """Return pi/q_mix for plans drawn from forced-root proposal components.

    A component is the incumbent autoregressive plan policy with zero or more
    turn-root actions forced. All non-forced decisions follow the incumbent.
    The returned balance-heuristic ratio corrects the equally allocated
    component mixture back to the incumbent conversation-plan measure.
    """

    roots = [tuple(int(action) for action in plan) for plan in sampled_roots]
    probabilities = [
        {int(action): float(value) for action, value in row.items()}
        for row in incumbent_root_probabilities
    ]
    components = [dict(component) for component in proposal_components]
    if not roots or len(roots) != len(components):
        raise ValueError("One sampled plan is required per proposal component")
    if not probabilities or any(len(plan) != len(probabilities) for plan in roots):
        raise ValueError("Every sampled plan must provide one root per turn")
    for turn, row in enumerate(probabilities):
        if not row or any(
            not np.isfinite(value) or value <= 0.0 for value in row.values()
        ):
            raise ValueError("Incumbent root probabilities must be finite and positive")
        if not np.isclose(sum(row.values()), 1.0, rtol=0.0, atol=1e-8):
            raise ValueError(f"Turn {turn} incumbent probabilities must sum to one")
    for component in components:
        for turn, action in component.items():
            if turn < 0 or turn >= len(probabilities):
                raise ValueError("Forced-root component references an invalid turn")
            if action not in probabilities[turn]:
                raise ValueError("Forced-root component uses an unavailable action")
    for plan in roots:
        if any(action not in probabilities[turn] for turn, action in enumerate(plan)):
            raise ValueError("Sampled plan root is outside the incumbent support")

    mixture_density_ratios = np.asarray(
        [
            np.mean(
                [
                    component_density_ratio(plan, probabilities, component)
                    for component in components
                ]
            )
            for plan in roots
        ],
        dtype=np.float64,
    )
    if np.any(~np.isfinite(mixture_density_ratios)) or np.any(
        mixture_density_ratios <= 0.0
    ):
        raise ValueError("Proposal mixture has no density for one sampled plan")
    weights = 1.0 / mixture_density_ratios
    defensive_components = sum(not component for component in components)
    if defensive_components:
        maximum = len(components) / defensive_components
        if np.any(weights > maximum + 1e-10):
            raise ValueError("Defensive-mixture importance bound was violated")
    ess = float(np.sum(weights) ** 2 / np.sum(weights**2))
    return weights, {
        "proposal_components": len(components),
        "defensive_components": defensive_components,
        "forced_components": len(components) - defensive_components,
        "minimum_importance_weight": float(np.min(weights)),
        "maximum_importance_weight": float(np.max(weights)),
        "importance_effective_sample_size": ess,
    }


def component_density_ratio(
    sampled_roots: Sequence[int],
    incumbent_root_probabilities: Sequence[Mapping[int, float]],
    forced_roots: ForcedRoots,
) -> float:
    """Compute q_component(z) / pi(z) for one sampled conversation plan."""

    ratio = 1.0
    for turn, forced_action in forced_roots.items():
        if int(sampled_roots[turn]) != int(forced_action):
            return 0.0
        probability = float(incumbent_root_probabilities[turn][forced_action])
        if not np.isfinite(probability) or probability <= 0.0:
            raise ValueError("Forced action lacks positive incumbent probability")
        ratio /= probability
    return ratio


def rank_spread_action_indices(
    probabilities: Mapping[int, float],
    count: int,
    *,
    excluded_indices: Sequence[int] = (),
) -> tuple[int, ...]:
    """Select probability-rank strata spanning likely through rare actions."""

    if count < 0:
        raise ValueError("Stratum count must be non-negative")
    excluded = {int(value) for value in excluded_indices}
    ranked = sorted(
        (
            (int(action), float(probability))
            for action, probability in probabilities.items()
            if int(action) not in excluded
        ),
        key=lambda row: (-row[1], row[0]),
    )
    if any(not np.isfinite(value) or value <= 0.0 for _, value in ranked):
        raise ValueError("Action probabilities must be finite and positive")
    if count == 0 or not ranked:
        return ()
    if count >= len(ranked):
        return tuple(action for action, _ in ranked)
    positions = np.rint(np.linspace(0, len(ranked) - 1, count)).astype(int)
    if len(set(map(int, positions))) != count:
        raise RuntimeError("Rank-spread selection produced duplicate strata")
    return tuple(ranked[int(position)][0] for position in positions)
