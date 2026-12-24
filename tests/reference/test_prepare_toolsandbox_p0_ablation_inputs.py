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
    assert set(manifest["arms"]) == {"positive-hard"}
    assert manifest["arms"]["positive-hard"]["records"] == 3
    selected = [
        json.loads(line) for line in (output / "positive-hard.jsonl").read_text().splitlines()
    ]
    assert {row["task_id"]: (row["pipeline"], row["similarity"]) for row in selected} == {
        "a": (["y"], 1.0), "b": (["z"], 1.0), "c": (["w"], 0.0),
    }
