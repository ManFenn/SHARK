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
        for figure in pack.README_FIGURES:
            assert f"SHARK/{figure}" in bundled.namelist()
            for readme in ("README.md", "README.zh-CN.md"):
                assert figure in bundled.read(f"SHARK/{readme}").decode("utf-8")
    assert not (root / "shark" / "native_bfcl.py").exists()
    assert not (root / "shark" / "head.py").exists()
