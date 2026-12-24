from __future__ import annotations

from collections.abc import Sequence


SERVICE_REPAIR_PREFIXES: dict[str, tuple[str, ...]] = {
    "wifi": (
        "get_wifi_status",
        "get_low_battery_mode_status",
        "set_low_battery_mode_status",
        "set_wifi_status",
    ),
    "cellular": (
        "get_cellular_service_status",
        "get_low_battery_mode_status",
        "set_low_battery_mode_status",
        "set_cellular_service_status",
    ),
    "location": (
        "get_location_service_status",
        "get_low_battery_mode_status",
        "set_low_battery_mode_status",
        "set_location_service_status",
    ),
}

ACTION_PREREQUISITES: dict[str, tuple[str, ...]] = {
    "search_holiday": SERVICE_REPAIR_PREFIXES["wifi"],
    "send_message_with_phone_number": SERVICE_REPAIR_PREFIXES["cellular"],
    "get_current_location": SERVICE_REPAIR_PREFIXES["location"],
    "set_wifi_status": SERVICE_REPAIR_PREFIXES["wifi"][:-1],
    "set_cellular_service_status": SERVICE_REPAIR_PREFIXES["cellular"][:-1],
    "set_location_service_status": SERVICE_REPAIR_PREFIXES["location"][:-1],
}


def expand_dependency_closure(seed_pipeline: Sequence[str]) -> list[str]:
    """Add declared operational prerequisites while preserving seed order."""

    expanded: list[str] = []
    seen: set[str] = set()
    for action in seed_pipeline:
        for prerequisite in ACTION_PREREQUISITES.get(action, ()):
            if prerequisite not in seen:
                expanded.append(prerequisite)
                seen.add(prerequisite)
        if action not in seen:
            expanded.append(action)
            seen.add(action)
    return expanded
