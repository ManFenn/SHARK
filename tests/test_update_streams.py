import copy
import json
from pathlib import Path

import pytest

from shark.data.loaders import BFCLStream
from shark.data.refined_stream import build_update_manifest
from shark.data.stream_builder import build_manifest


@pytest.fixture
def base_stream(tmp_path):
    tools = [{"name": f"tool_{i:03d}"} for i in range(128)]

    def record(conversation, tool):
        return {"sample_id": conversation + ":0", "conversation_id": conversation,
                "turn_index": 0, "task_text": "Task", "pipeline": [tool],
                "available_tools": tools}

    records = {
        "train": [record(f"train_{i}", tool["name"]) for i, tool in enumerate(tools)],
        "validation": [record("val", tools[0]["name"])],
        "heldout": [record("test", tools[-1]["name"])],
    }
    sources = {}
    for split, rows in records.items():
        sources[split] = tmp_path / f"{split}.jsonl"
        sources[split].write_text("\n".join(json.dumps(row) for row in rows))
    manifest = build_manifest(records, sources, phase_count=5, seed=20260719)
    return records, manifest


@pytest.mark.parametrize("updates,limit", [(3, 26), (16, 5), (76, 1)])
def test_update_settings_preserve_startup_and_all_data(base_stream, updates, limit):
    records, base = base_stream
    refined = build_update_manifest(base, updates)
    assert len(refined["phases"]) == updates + 1
    assert refined["phases"][0]["active_tools"] == base["phases"][1]["active_tools"]
    for split in records:
        assert refined["phases"][0]["splits"][split]["all_seen"] == base["phases"][1]["splits"][split]["all_seen"]
        assert refined["phases"][-1]["splits"][split]["all_seen"] == base["phases"][-1]["splits"][split]["all_seen"]
    assert all(len(p["new_tools"]) <= limit for p in refined["phases"][1:])
    released = [sample for p in refined["phases"]
                for sample in p["splits"]["train"]["new"]["sample_ids"]]
    assert len(released) == len(set(released)) == len(records["train"])
    assert set(released) == {row["sample_id"] for row in records["train"]}
    policy = refined["training_policy"]
    assert policy["reuse_startup_checkpoint"]
    assert policy["per_nonempty_update_discount"] == 0.9
    assert policy["empty_release_head_unchanged"]


@pytest.mark.parametrize("updates", [3, 16, 76])
def test_continuation_api_excludes_startup_and_preserves_macro_boundaries(base_stream, updates):
    records, base = base_stream
    refined = build_update_manifest(base, updates)
    stream = BFCLStream(Path("."), records, refined)
    assert len(stream.update_steps()) == updates
    assert stream.update_steps()[0]["phase"] == 1
    startup_ids = {row["sample_id"] for row in stream.tasks("train", 0)}
    for phase in stream.update_steps():
        rows = stream.tasks("train", phase["phase"])
        assert not startup_ids & {row["sample_id"] for row in rows}
        active = set(phase["active_tools"])
        assert all(set(row["pipeline"]) <= active for row in rows)
        assert all({tool["name"] for tool in row["available_tools"]} == active for row in rows)
    checkpoints = stream.paper_checkpoints()
    assert [row["active_tools"] for row in checkpoints] == [52, 77, 103, 128]
    for row, base_phase in zip(checkpoints, base["phases"][1:]):
        assert stream.phase(row["phase"])["active_tools"] == base_phase["active_tools"]
    with pytest.raises(ValueError):
        stream.phase(updates + 1)


def test_schedule_does_not_depend_on_heldout_requirements(base_stream):
    _, base = base_stream
    changed = copy.deepcopy(base)
    changed["conversation_release"]["heldout"]["test"]["required_tools"] = [
        base["phases"][-1]["new_tools"][0]]
    # Recompute only heldout eligibility to keep the synthetic base coherent.
    item = changed["conversation_release"]["heldout"]["test"]
    item["release_phase"] = 4
    from shark.data.stream_builder import phase_buckets
    for p in changed["phases"]:
        p["splits"]["heldout"] = phase_buckets(changed["conversation_release"]["heldout"], p["phase"])
    assert build_update_manifest(base, 76)["tool_introduction_phase"] == build_update_manifest(changed, 76)["tool_introduction_phase"]


def test_invalid_update_count_and_raw_api_are_rejected(base_stream):
    records, base = base_stream
    with pytest.raises(ValueError):
        build_update_manifest(base, 5)
    with pytest.raises(ValueError):
        BFCLStream(Path("."), records, base).update_steps()
