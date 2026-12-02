import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from evaluate_bfcl_continual_free_running import (
    assert_shared_startup_predictions,
    build_head_snapshots,
    load_or_fit_shared_startup_head,
    longest_common_subsequence_length,
    normalized_auc,
    normalized_auc_over_axis,
    pipeline_metrics,
    sequence_f1,
    set_f1,
    validate_model_contract,
)
from cag.model.analytic_action_head import AnalyticActionHead


class EvaluateBfclContinualFreeRunningTest(unittest.TestCase):
    def test_model_path_relocation_requires_same_directory_name(self) -> None:
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as temporary:
            model = Path(temporary) / "Qwen3-4B"
            model.mkdir()
            (model / "config.json").write_text("{}", encoding="utf-8")
            cache = {"model": np.asarray("/old/server/models/Qwen3-4B")}

            contract = validate_model_contract(
                cache, str(model), allow_path_relocation=True
            )

            self.assertTrue(contract["path_relocated"])
            self.assertEqual(len(contract["runtime_config_sha256"]), 64)
            with self.assertRaisesRegex(ValueError, "directory names differ"):
                validate_model_contract(
                    {"model": np.asarray("/old/server/models/OtherModel")},
                    str(model),
                    allow_path_relocation=True,
                )

    def test_shared_startup_is_identical_and_not_retrained(self) -> None:
        cache = {
            "actions": np.asarray(["a", "b", "<END_PIPELINE>"]),
            "train_features": np.asarray(
                [[2.0, 0.0], [1.0, 0.0], [0.0, 2.0], [0.0, 1.0]]
            ),
            "train_targets": np.asarray(
                [
                    [1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 1.0],
                ]
            ),
            "train_masks": np.ones((4, 3), dtype=bool),
            "train_sample_ids": np.asarray(["p0a", "p0b", "p1a", "p1b"]),
            "train_canonical_mask": np.ones(4, dtype=bool),
            "train_canonical_targets": np.asarray(
                [
                    [1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 1.0],
                ]
            ),
        }
        manifest = {
            "tool_introduction_phase": {"a": 0, "b": 0},
            "phases": [
                {
                    "phase": 0,
                    "splits": {
                        "train": {"new": {"sample_ids": ["p0a", "p0b"]}}
                    },
                },
            ],
        }
        shared = AnalyticActionHead.fit(
            cache["train_features"][:2], cache["train_targets"][:2], ridge=0.1
        )
        costs: dict = {}

        snapshots = build_head_snapshots(
            cache,
            manifest,
            ridge=0.1,
            forgetting_factor=0.9,
            replay_capacity=2,
            seed=7,
            linear_epochs=1,
            mlp_epochs=1,
            training_cost=costs,
            shared_startup_head=shared,
        )

        self.assertTrue(assert_shared_startup_predictions(cache, snapshots[0]))
        for model in (
            "acil_rls_no_replay",
            "bp_linear_no_replay",
            "bp_mlp_no_replay",
        ):
            self.assertEqual(costs[model]["phase_update_seconds"][0], 0.0)

    def test_locked_acil_allows_bp_to_fit_independent_startup(self) -> None:
        cache = {
            "actions": np.asarray(["a", "b", "<END_PIPELINE>"]),
            "train_features": np.asarray(
                [[2.0, 0.0], [1.0, 0.0], [0.0, 2.0], [0.0, 1.0]]
            ),
            "train_targets": np.asarray(
                [
                    [1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 1.0],
                ]
            ),
            "train_masks": np.ones((4, 3), dtype=bool),
            "train_sample_ids": np.asarray(["p0a", "p0b", "p0c", "p0d"]),
            "train_canonical_mask": np.ones(4, dtype=bool),
            "train_canonical_targets": np.asarray(
                [
                    [1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 1.0],
                ]
            ),
        }
        manifest = {
            "tool_introduction_phase": {"a": 0, "b": 0},
            "phases": [
                {
                    "phase": 0,
                    "splits": {
                        "train": {
                            "new": {"sample_ids": ["p0a", "p0b", "p0c", "p0d"]}
                        }
                    },
                }
            ],
        }
        locked = AnalyticActionHead.fit(
            cache["train_features"], cache["train_targets"], ridge=0.1
        )
        costs: dict = {}

        snapshots = build_head_snapshots(
            cache,
            manifest,
            ridge=0.1,
            forgetting_factor=0.9,
            replay_capacity=2,
            seed=7,
            linear_learning_rate=0.03,
            linear_epochs=50,
            mlp_learning_rate=0.03,
            mlp_epochs=50,
            bp_objective="squared_error",
            training_cost=costs,
            shared_startup_head=locked,
            bp_independent_startup=True,
        )

        np.testing.assert_array_equal(
            snapshots[0]["acil_rls_no_replay"].weights, locked.weights
        )
        self.assertGreater(costs["bp_linear_no_replay"]["phase_update_seconds"][0], 0.0)
        self.assertGreater(costs["bp_mlp_no_replay"]["phase_update_seconds"][0], 0.0)

    def test_persisted_shared_startup_is_loaded_instead_of_refit(self) -> None:
        cache = {
            "train_features": np.asarray(
                [[2.0, 0.0], [1.0, 0.0], [0.0, 2.0]]
            ),
            "train_targets": np.asarray(
                [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
            ),
            "train_sample_ids": np.asarray(["p0a", "p1a", "p2a"]),
            "train_masks": np.ones((3, 2), dtype=bool),
            "train_canonical_mask": np.ones(3, dtype=bool),
            "train_canonical_targets": np.asarray(
                [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
            ),
        }
        manifest = {
            "manifest_sha256": "manifest-sha",
            "phases": [
                {
                    "phase": phase,
                    "splits": {
                        "train": {"new": {"sample_ids": [f"p{phase}a"]}}
                    },
                }
                for phase in range(3)
            ],
        }
        with TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / "startup.npz"
            first, first_metadata = load_or_fit_shared_startup_head(
                cache,
                manifest,
                checkpoint,
                cache_sha256="cache-sha",
                manifest_sha256="manifest-sha",
                ridge=0.1,
                forgetting_factor=0.9,
                base_phase_count=2,
            )
            changed_cache = dict(cache)
            changed_cache["train_features"] = np.zeros_like(
                cache["train_features"]
            )
            second, second_metadata = load_or_fit_shared_startup_head(
                changed_cache,
                manifest,
                checkpoint,
                cache_sha256="cache-sha",
                manifest_sha256="manifest-sha",
                ridge=0.1,
                forgetting_factor=0.9,
                base_phase_count=2,
            )

            np.testing.assert_array_equal(first.weights, second.weights)
            np.testing.assert_array_equal(first.precision, second.precision)
            self.assertEqual(
                first_metadata["checkpoint_sha256"],
                second_metadata["checkpoint_sha256"],
            )
            with self.assertRaisesRegex(ValueError, "contract mismatch"):
                load_or_fit_shared_startup_head(
                    cache,
                    manifest,
                    checkpoint,
                    cache_sha256="different-cache",
                    manifest_sha256="manifest-sha",
                    ridge=0.1,
                    forgetting_factor=0.9,
                    base_phase_count=2,
                )

    def test_no_replay_snapshots_and_costs_cover_each_phase(self) -> None:
        cache = {
            "actions": np.asarray(["a", "b", "<END_PIPELINE>"]),
            "train_features": np.asarray(
                [[2.0, 0.0], [1.0, 0.0], [0.0, 2.0], [0.0, 1.0]]
            ),
            "train_targets": np.asarray(
                [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0],
                 [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
            ),
            "train_masks": np.ones((4, 3), dtype=bool),
            "train_sample_ids": np.asarray(["p0a", "p0b", "p1a", "p1b"]),
            "train_canonical_mask": np.ones(4, dtype=bool),
            "train_canonical_targets": np.asarray(
                [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0],
                 [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
            ),
        }
        manifest = {
            "tool_introduction_phase": {"a": 0, "b": 1},
            "phases": [
                {"phase": 0, "splits": {"train": {"new": {
                    "sample_ids": ["p0a", "p0b"]
                }}}},
                {"phase": 1, "splits": {"train": {"new": {
                    "sample_ids": ["p1a", "p1b"]
                }}}},
            ],
        }
        costs: dict = {}
        pre_update: list[dict] = []

        snapshots = build_head_snapshots(
            cache,
            manifest,
            ridge=0.1,
            forgetting_factor=0.9,
            replay_capacity=2,
            seed=7,
            sgd_epochs=2,
            training_cost=costs,
            pre_update_snapshots=pre_update,
        )

        self.assertEqual(len(snapshots), 2)
        self.assertEqual(len(pre_update), 2)
        for name in (
            "online_sgd_no_replay",
            "ewc_no_replay",
            "lwf_no_replay",
            "acil_rls_no_replay",
        ):
            self.assertIn(name, snapshots[-1])
            self.assertEqual(len(costs[name]["phase_update_seconds"]), 2)
            self.assertEqual(costs[name]["raw_replay_bytes"], 0)
            self.assertFalse(costs[name]["model_load_included"])
        self.assertGreater(costs["reservoir_replay_2"]["raw_replay_bytes"], 0)
        self.assertTrue(
            costs["offline_full_stream_oracle"]["uses_future_training_data"]
        )
        np.testing.assert_allclose(
            pre_update[1]["online_sgd_no_replay"].weights,
            snapshots[0]["online_sgd_no_replay"].weights,
        )

    def test_normalized_auc_uses_trapezoids(self) -> None:
        self.assertEqual(normalized_auc([]), 0.0)
        self.assertEqual(normalized_auc([0.5]), 0.5)
        self.assertAlmostEqual(normalized_auc([0.0, 1.0, 1.0]), 0.75)
        self.assertAlmostEqual(
            normalized_auc_over_axis([0.0, 1.0, 1.0], [2, 3, 5]),
            5.0 / 6.0,
        )

    def test_merge_startup_phases_uses_union_of_boolean_rows(self) -> None:
        cache = {
            "actions": np.asarray(["a", "b", "<END_PIPELINE>"]),
            "train_features": np.asarray(
                [[2.0, 0.0], [1.0, 0.0], [0.0, 2.0], [0.0, 1.0]]
            ),
            "train_targets": np.asarray(
                [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0],
                 [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
            ),
            "train_masks": np.ones((4, 3), dtype=bool),
            "train_sample_ids": np.asarray(["p0a", "p0b", "p1a", "p1b"]),
            "train_canonical_mask": np.ones(4, dtype=bool),
            "train_canonical_targets": np.asarray(
                [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0],
                 [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
            ),
        }
        manifest = {
            "tool_introduction_phase": {"a": 0, "b": 1},
            "phases": [
                {"phase": 0, "splits": {"train": {"new": {
                    "sample_ids": ["p0a", "p0b"]
                }}}},
                {"phase": 1, "splits": {"train": {"new": {
                    "sample_ids": ["p1a", "p1b"]
                }}}},
            ],
        }

        snapshots = build_head_snapshots(
            cache,
            manifest,
            ridge=0.1,
            forgetting_factor=0.9,
            replay_capacity=2,
            seed=7,
            linear_epochs=1,
            mlp_epochs=1,
            merge_startup_phases=True,
        )

        self.assertEqual(len(snapshots), 2)

    def test_sequence_and_set_metrics_handle_order_and_duplicates(self) -> None:
        self.assertEqual(longest_common_subsequence_length(["a", "b"], ["b", "a"]), 1)
        self.assertAlmostEqual(sequence_f1(["a", "b"], ["b", "a"]), 0.5)
        self.assertEqual(set_f1(["a", "a", "b"], ["a", "b"]), 1.0)

    def test_pipeline_metrics_choose_best_valid_solution_and_audit_masks(self) -> None:
        rows = [
            {
                "sample_id": "x",
                "pipeline": ["a", "b"],
                "valid_pipelines": [["a", "b"], ["b"]],
                "available_tools": [{"name": "a"}, {"name": "b"}],
            },
            {
                "sample_id": "y",
                "pipeline": ["a"],
                "available_tools": [{"name": "a"}],
            },
        ]

        metrics = pipeline_metrics(
            rows,
            {"x": ["b"], "y": ["future", "future", "future"]},
            active_tools={"a", "b"},
            max_actions=3,
        )

        self.assertEqual(metrics["pipeline_exact"], 0.5)
        self.assertEqual(metrics["canonical_pipeline_exact"], 0.0)
        self.assertEqual(metrics["no_end_rate"], 0.5)
        self.assertEqual(metrics["future_or_unavailable_action_rate"], 0.75)


if __name__ == "__main__":
    unittest.main()
