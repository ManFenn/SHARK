import importlib.util
from pathlib import Path
from zipfile import ZipFile

def test_original_sources_are_the_method_entry_points():
    from shark import AnalyticActionHead, ActionTokenRegistry
    assert AnalyticActionHead.__module__ == "cag.model.analytic_action_head"
    assert ActionTokenRegistry.__module__ == "cag.model.action_tokens"


def test_source_archive_contains_original_method_not_reimplementation(tmp_path):
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("pack", root / "tools/build_code_release.py")
    pack = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pack)
    archive = tmp_path / "source.zip"
    result = pack.build(archive)
    assert result["bytes"] < 1_048_576
    with ZipFile(archive) as bundled:
        members = set(bundled.namelist())
        assert {
            "SHARK/shark/data/loaders.py",
            "SHARK/experiments/sample_teacher_pipelines.py",
            "SHARK/experiments/evaluate_teacher_pipelines.py",
            "SHARK/experiments/train_toolsandbox_positive_hard_acil.py",
            "SHARK/experiments/run_toolsandbox_pilot.py",
            "SHARK/experiments/sample_toolhop_teacher_pipelines.py",
            "SHARK/experiments/run_toolhop_pair.py",
            "SHARK/experiments/run_bfcl_executor_pair.py",
        } <= members
        assert {
            "SHARK/experiments/score_teacher_pipeline_candidates.py",
            "SHARK/cag/planning/eaglet_baseline.py",
            "SHARK/cag/planning/awm_baseline.py",
            "SHARK/cag/model/continual_baselines.py",
            "SHARK/cag/model/kernel_center_action_head.py",
            "SHARK/cag/model/linear_action_head.py",
            "SHARK/cag/model/mlp_action_head.py",
            "SHARK/cag/planning/oracle.py",
        }.isdisjoint(members)
        sampler = bundled.read("SHARK/experiments/sample_toolhop_teacher_pipelines.py").decode()
        assert "build_teacher_prompt" not in sampler
        assert not any(name.startswith("SHARK/assets/") for name in members)
    assert not (root / "shark" / "native_bfcl.py").exists()
    assert not (root / "shark" / "head.py").exists()


def test_only_toolsandbox_teacher_prompt_is_exposed():
    from cag.planning import teacher_sampling

    assert hasattr(teacher_sampling, "build_teacher_prompt")
    assert not hasattr(teacher_sampling, "build_candidate_scoring_prompt")


def test_toolsandbox_manifest_accepts_legacy_and_exported_ids(tmp_path, monkeypatch):
    import json
    import sys

    from build_toolsandbox_full_manifest import main
    from run_toolsandbox_pilot import _select_tasks_from_metrics

    source = tmp_path / "guidance.jsonl"
    manifest = tmp_path / "manifest.json"
    rows = [{"task_id": "legacy"}, {"task_id": "exported_all_tools"}]
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    monkeypatch.setattr(sys, "argv", [
        "build_toolsandbox_full_manifest", "--guidance-data", str(source),
        "--output", str(manifest), "--expected-records", "2",
    ])
    main()
    assert json.loads(manifest.read_text())["training_task_ids"] == [
        "legacy_all_tools", "exported_all_tools",
    ]
    assert _select_tasks_from_metrics(rows, manifest, "training") == rows
