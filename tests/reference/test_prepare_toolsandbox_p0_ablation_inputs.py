import json

from prepare_toolsandbox_p0_ablation_inputs import main


def test_prepares_fixed_outcome_ablation_inputs(tmp_path, monkeypatch) -> None:
    source = tmp_path / "outcomes.jsonl"
    rows = [
        {"task_id": "a", "pipeline": ["x"], "status": "ok", "similarity": 0.0, "round_index": 0},
        {"task_id": "a", "pipeline": ["y"], "status": "ok", "similarity": 0.7, "round_index": 1},
        {"task_id": "b", "pipeline": ["z"], "status": "ok", "similarity": 0.4, "round_index": 0},
        {"task_id": "c", "pipeline": ["w"], "status": "ok", "similarity": 0.0, "round_index": 0},
    ]
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    output = tmp_path / "prepared"
    monkeypatch.setattr(
        "sys.argv",
        ["prepare", "--evaluations", str(source), "--output-dir", str(output)],
    )

    main()

    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["task_count"] == 3
    assert manifest["arms"]["single-hard-teacher"]["records"] == 3
    assert manifest["arms"]["all-unfiltered"]["records"] == 4
    assert manifest["arms"]["positive-hard"]["records"] == 3
    assert manifest["arms"]["positive-soft"]["records"] == 3
    assert manifest["accepted_direct"]["tasks_with_positive_support"] == 2
    teacher = json.loads((output / "teacher-direct-metrics.json").read_text())
    assert teacher["generated_pipelines"] == {"a": ["x"], "b": ["z"], "c": ["w"]}
    accepted = json.loads((output / "accepted-direct-metrics.json").read_text())
    assert accepted["generated_pipelines"] == {"a": ["y"], "b": ["z"], "c": []}
