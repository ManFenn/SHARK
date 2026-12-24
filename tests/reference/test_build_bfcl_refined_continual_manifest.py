import unittest
from pathlib import Path

from build_bfcl_refined_continual_manifest import build_refined_manifest


class RefinedContinualManifestTest(unittest.TestCase):
    def test_preserves_startup_and_macro_order_while_refining(self) -> None:
        base = _base_manifest()

        first = build_refined_manifest(
            base,
            base_manifest_path=Path("base.json"),
            startup_base_phases=2,
            tools_per_increment=2,
        )
        second = build_refined_manifest(
            base,
            base_manifest_path=Path("base.json"),
            startup_base_phases=2,
            tools_per_increment=2,
        )

        self.assertEqual(first, second)
        self.assertEqual(first["phases"][0]["new_tools"], ["a", "b"])
        self.assertEqual(first["startup_phase_count"], 1)
        self.assertTrue(
            all(len(phase["new_tools"]) <= 2 for phase in first["phases"][1:])
        )
        phase_by_tool = first["tool_introduction_phase"]
        self.assertLess(phase_by_tool["c"], phase_by_tool["f"])
        self.assertLess(phase_by_tool["d"], phase_by_tool["f"])
        self.assertLess(phase_by_tool["e"], phase_by_tool["f"])
        self.assertEqual(
            first["conversation_release"]["heldout"]["h1"]["release_phase"],
            max(phase_by_tool["a"], phase_by_tool["g"]),
        )
        self.assertEqual(len(first["manifest_sha256"]), 64)

    def test_one_tool_stream_adds_exactly_one_tool_after_startup(self) -> None:
        manifest = build_refined_manifest(
            _base_manifest(),
            base_manifest_path=Path("base.json"),
            startup_base_phases=2,
            tools_per_increment=1,
        )

        self.assertTrue(
            all(len(phase["new_tools"]) == 1 for phase in manifest["phases"][1:])
        )
        self.assertEqual(manifest["phase_count"], 6)


def _base_manifest() -> dict:
    release = {
        "train": {
            "t1": _conversation(["a"], ["t1"]),
            "t2": _conversation(["c", "d"], ["t2"]),
            "t3": _conversation(["e"], ["t3"]),
            "t4": _conversation(["f", "g"], ["t4"]),
        },
        "validation": {"v1": _conversation(["b", "e"], ["v1"])},
        "heldout": {"h1": _conversation(["a", "g"], ["h1"])},
    }
    introduction = {"a": 0, "b": 1, "c": 2, "d": 2, "e": 2, "f": 3, "g": 3}
    return {
        "manifest_sha256": "b" * 64,
        "seed": 17,
        "sources": {
            split: {"path": f"{split}.jsonl", "sha256": split, "records": 1}
            for split in release
        },
        "tool_introduction_phase": introduction,
        "conversation_release": release,
        "phases": [
            {"phase": phase, "new_tools": [
                tool for tool, introduced in introduction.items() if introduced == phase
            ]}
            for phase in range(4)
        ],
        "boundary": "test",
    }


def _conversation(required: list[str], sample_ids: list[str]) -> dict:
    return {
        "release_phase": 0,
        "required_tools": required,
        "composition": False,
        "sample_ids": sample_ids,
    }


if __name__ == "__main__":
    unittest.main()
