import unittest

import numpy as np

from evaluate_bfcl_continual import active_indices, evaluate_rows, validate_selection


class _IdentityHead:
    def scores(self, features: np.ndarray) -> np.ndarray:
        return features


class EvaluateBfclContinualTest(unittest.TestCase):
    def test_active_indices_keep_end_and_mask_future_tools(self) -> None:
        cache = {"actions": np.asarray(["a", "b", "<END>"])}
        manifest = {"tool_introduction_phase": {"a": 0, "b": 1}}
        phase = {"active_tools": ["a"]}

        actual = active_indices(cache, phase, manifest)

        np.testing.assert_array_equal(actual, [True, False, True])

    def test_metrics_group_canonical_prefixes_by_sample(self) -> None:
        arrays = {
            "features": np.asarray(
                [[3.0, 1.0, 0.0], [0.0, 2.0, 1.0], [0.0, 1.0, 3.0]]
            ),
            "targets": np.asarray(
                [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
            ),
            "masks": np.ones((3, 3), dtype=bool),
            "sample_ids": np.asarray(["x", "x", "y"]),
            "canonical_mask": np.ones(3, dtype=bool),
            "canonical_targets": np.asarray(
                [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
            ),
        }

        metrics = evaluate_rows(
            _IdentityHead(), arrays, np.ones(3, dtype=bool), np.ones(3, dtype=bool)
        )

        self.assertAlmostEqual(metrics["next_action_top1"], 2 / 3)
        self.assertAlmostEqual(
            metrics["canonical_teacher_forced_pipeline_exact"], 0.5
        )
        self.assertEqual(metrics["samples"], 2)

    def test_heldout_rejects_a_different_feature_cache(self) -> None:
        selection = {
            "stage": "validation",
            "manifest_sha256": "manifest",
            "feature_cache_sha256": "validation-cache",
            "selected": {"ridge": 0.001, "forgetting_factor": 1.0},
        }

        with self.assertRaisesRegex(ValueError, "do not match"):
            validate_selection(
                selection,
                {"actions": np.asarray(["a", "<END>"])},
                {"manifest_sha256": "manifest"},
                "different-heldout-cache",
            )


if __name__ == "__main__":
    unittest.main()
