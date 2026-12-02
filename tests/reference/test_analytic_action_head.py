import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from cag.model import AnalyticActionHead, build_prefix_targets
from cag.model.qwen_action_features import FrozenQwenActionFeatures
from train_static_acil import (
    _load_tool_contracts,
    _next_action_topk_accuracy,
    _load_split_manifest,
    _partition_tasks_by_action_coverage,
    _pipeline_recall,
    _split_task_ids,
    _split_task_ids_three_way,
    _target_ranks,
)


class AnalyticActionHeadTest(unittest.TestCase):
    def test_load_tool_contracts_wraps_functions_in_stable_order(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "tools.json"
            path.write_text(
                '{"z":{"name":"z"},"a":{"name":"a"}}', encoding="utf-8"
            )

            tools = _load_tool_contracts(path)

        self.assertEqual(
            [tool["function"]["name"] for tool in tools],
            ["a", "z"],
        )

    def test_tool_aware_features_append_actions_to_shared_prefix(self) -> None:
        extractor = object.__new__(FrozenQwenActionFeatures)
        extractor.feature_prompt = "raw"
        extractor.tool_contracts = [
            {"type": "function", "function": {"name": "search"}}
        ]
        extractor.registry = SimpleNamespace(
            start_token="START",
            token_for_action=lambda action: f"ACTION:{action}",
        )

        class FakeTokenizer:
            @staticmethod
            def add_special_tokens(_tokens: object) -> None:
                return None

            @staticmethod
            def convert_tokens_to_ids(tokens: object) -> object:
                mapping = {"<|action_guidance_slot|>": 99, "START": 10, "ACTION:x": 11}
                if isinstance(tokens, list):
                    return [mapping[token] for token in tokens]
                return mapping[tokens]

            @staticmethod
            def apply_chat_template(_messages: object, **kwargs: object) -> list[int]:
                self_tools = kwargs.get("tools")
                if not self_tools:
                    raise AssertionError("tools were not supplied")
                return [1, 99, 2]

        extractor.tokenizer = FakeTokenizer()

        self.assertEqual(extractor._input_ids("task", ["x"]), [1, 10, 11])
    def test_explicit_split_manifest_is_disjoint_and_complete(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "split.json"
            path.write_text(
                '{"train_task_ids":["a"],"validation_task_ids":["b"],'
                '"heldout_task_ids":["c"]}',
                encoding="utf-8",
            )

            splits = _load_split_manifest(path, {"a", "b", "c"})

        self.assertEqual(splits, (["a"], ["b"], ["c"]))

    def test_explicit_split_manifest_rejects_omissions(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "split.json"
            path.write_text(
                '{"train_task_ids":["a"],"validation_task_ids":[],'
                '"heldout_task_ids":["b"]}',
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "omits"):
                _load_split_manifest(path, {"a", "b", "c"})

    def test_target_ranks_match_stable_argmax_tie_breaking(self) -> None:
        scores = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0]])
        targets = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])

        np.testing.assert_array_equal(_target_ranks(scores, targets), [3, 3])
        self.assertEqual(_next_action_topk_accuracy(scores, targets, 2), 0.0)
        self.assertEqual(_next_action_topk_accuracy(scores, targets, 3), 1.0)

    def test_target_ranks_accept_any_supported_next_action(self) -> None:
        scores = np.array([[0.9, 0.8, 0.7]])
        targets = np.array([[0.0, 0.5, 0.5]])

        np.testing.assert_array_equal(_target_ranks(scores, targets), [2])
        self.assertEqual(_next_action_topk_accuracy(scores, targets, 1), 0.0)
        self.assertEqual(_next_action_topk_accuracy(scores, targets, 2), 1.0)

    def test_task_coverage_accepts_any_fully_seen_pipeline(self) -> None:
        pipelines = {
            "covered": [["seen", "new"], ["seen"]],
            "unseen": [["new"]],
        }

        covered, unseen = _partition_tasks_by_action_coverage(
            ["covered", "unseen"], pipelines, {"seen", "<END_PIPELINE>"}
        )

        self.assertEqual(covered, ["covered"])
        self.assertEqual(unseen, ["unseen"])

    def test_pipeline_recall_accepts_any_beam_and_valid_target(self) -> None:
        generated = {"task": [["wrong"], ["valid-b"]]}
        targets = {"task": [["valid-a"], ["valid-b"]]}

        self.assertEqual(_pipeline_recall(generated, targets, ["task"]), 1.0)

    def test_beam_generation_retains_non_greedy_pipeline(self) -> None:
        extractor = object.__new__(FrozenQwenActionFeatures)
        extractor.registry = SimpleNamespace(end_action="END")
        extractor.extract = lambda _task, prefix: np.array(
            [0 if not prefix else (1 if prefix == ("a",) else 2)],
            dtype=np.float64,
        )

        class FakeHead:
            weights = np.zeros((1, 3))

            @staticmethod
            def scores(features: np.ndarray) -> np.ndarray:
                state = int(features[0, 0])
                return np.array(
                    [[0.9, 1.0, -5.0] if state == 0 else [-5.0, -5.0, 1.0]]
                )

        beams = extractor.beam_generate(
            "task",
            FakeHead(),
            beam_size=2,
            max_actions=2,
            output_actions=("a", "b", "END"),
        )

        self.assertIn(["a"], beams)
        self.assertIn(["b"], beams)

    def test_generation_diagnostics_standardize_margin_by_leverage(self) -> None:
        extractor = object.__new__(FrozenQwenActionFeatures)
        extractor.registry = SimpleNamespace(end_action="END")
        extractor.extract = lambda _task, prefix: np.array(
            [1.0 if not prefix else 2.0], dtype=np.float64
        )
        head = AnalyticActionHead(
            weights=np.array([[2.0, 1.0, 0.0]]),
            precision=np.array([[4.0]]),
            ridge=1.0,
        )

        result = extractor.generate_with_diagnostics(
            "task", head, max_actions=1, output_actions=("a", "b", "END")
        )

        self.assertEqual(result["pipeline"], ["a"])
        self.assertAlmostEqual(result["steps"][0]["margin"], 1.0)
        self.assertAlmostEqual(result["steps"][0]["leverage"], 4.0)
        self.assertAlmostEqual(result["min_standardized_margin"], 0.5)

    def test_recursive_updates_match_batch_ridge_solution(self) -> None:
        features = np.array(
            [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, -1.0]]
        )
        targets = np.array(
            [[1.0, 0.0], [0.0, 1.0], [0.6, 0.4], [0.9, 0.1]]
        )
        batch = AnalyticActionHead.fit(features, targets, ridge=0.5)
        recursive = AnalyticActionHead.empty(2, 2, ridge=0.5)
        recursive.update(features, targets)
        np.testing.assert_allclose(recursive.weights, batch.weights, atol=1e-10)

    def test_dual_batch_solution_matches_recursive_updates(self) -> None:
        features = np.array([[1.0, 2.0, -1.0, 0.5], [0.0, 1.0, 3.0, -2.0]])
        targets = np.array([[0.8, 0.2], [0.1, 0.9]])
        batch = AnalyticActionHead.fit(features, targets, ridge=0.75)
        recursive = AnalyticActionHead.empty(4, 2, ridge=0.75)
        recursive.update(features, targets)
        np.testing.assert_allclose(recursive.weights, batch.weights, atol=1e-10)
        np.testing.assert_allclose(recursive.precision, batch.precision, atol=1e-10)

    def test_torch_dual_solver_matches_numpy_fp64(self) -> None:
        features = np.array([[1.0, 2.0, -1.0, 0.5], [0.0, 1.0, 3.0, -2.0]])
        targets = np.array([[0.8, 0.2], [0.1, 0.9]])

        expected = AnalyticActionHead.fit(features, targets, ridge=0.75)
        actual = AnalyticActionHead.fit(
            features,
            targets,
            ridge=0.75,
            solver="torch",
            device="cpu",
            dtype="float64",
        )

        np.testing.assert_allclose(actual.weights, expected.weights, atol=1e-10)
        np.testing.assert_allclose(actual.precision, expected.precision, atol=1e-10)

    def test_torch_primal_solver_matches_numpy_fp64_with_prior(self) -> None:
        features = np.array(
            [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, -1.0]]
        )
        targets = np.array(
            [[1.0, 0.0], [0.0, 1.0], [0.6, 0.4], [0.9, 0.1]]
        )
        prior = np.array([[0.1, -0.2], [0.3, 0.4]])

        expected = AnalyticActionHead.fit(
            features, targets, ridge=0.5, prior_weights=prior
        )
        actual = AnalyticActionHead.fit(
            features,
            targets,
            ridge=0.5,
            prior_weights=prior,
            solver="torch",
            device="cpu",
            dtype="float64",
        )

        np.testing.assert_allclose(actual.weights, expected.weights, atol=1e-10)
        np.testing.assert_allclose(actual.precision, expected.precision, atol=1e-10)

    def test_fit_rejects_unknown_solver_and_dtype(self) -> None:
        features = np.array([[1.0]])
        targets = np.array([[1.0]])

        with self.assertRaisesRegex(ValueError, "solver"):
            AnalyticActionHead.fit(features, targets, solver="bad")
        with self.assertRaisesRegex(ValueError, "dtype"):
            AnalyticActionHead.fit(features, targets, dtype="bfloat16")

    def test_head_round_trips_through_npz(self) -> None:
        head = AnalyticActionHead.empty(2, 3, ridge=0.25)
        head.update(np.array([[1.0, 2.0]]), np.array([[0.0, 1.0, 0.0]]))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "head.npz"
            head.save(str(path))
            loaded = AnalyticActionHead.load(str(path))
        np.testing.assert_allclose(loaded.weights, head.weights)
        np.testing.assert_allclose(loaded.precision, head.precision)
        self.assertEqual(loaded.ridge, head.ridge)

    def test_output_remap_preserves_old_scores_and_zeros_new_outputs(self) -> None:
        head = AnalyticActionHead.empty(2, 3, ridge=0.25)
        head.update(
            np.array([[1.0, 2.0], [-1.0, 0.5]]),
            np.array([[0.0, 1.0, 0.0], [0.5, 0.0, 0.5]]),
        )
        features = np.array([[0.25, -0.75], [2.0, 1.0]])
        old_labels = ("search", "book", "<END_PIPELINE>")
        new_labels = ("search", "book", "compare", "<END_PIPELINE>")

        expanded = head.remap_outputs(old_labels, new_labels)

        old_scores = head.scores(features)
        new_scores = expanded.scores(features)
        np.testing.assert_allclose(new_scores[:, :2], old_scores[:, :2])
        np.testing.assert_allclose(new_scores[:, 2], 0.0)
        np.testing.assert_allclose(new_scores[:, 3], old_scores[:, 2])
        self.assertIsNot(expanded.precision, head.precision)

    def test_output_remap_validates_label_shape(self) -> None:
        head = AnalyticActionHead.empty(2, 2)
        with self.assertRaisesRegex(ValueError, "do not match"):
            head.remap_outputs(("only-one",), ("only-one", "new"))

    def test_forgetting_factor_prioritizes_changed_recent_target(self) -> None:
        feature = np.array([[1.0]])
        old_target = np.array([[1.0, 0.0]])
        new_target = np.array([[0.0, 1.0]])
        stable = AnalyticActionHead.empty(1, 2, ridge=0.1)
        adaptive = AnalyticActionHead.empty(1, 2, ridge=0.1)
        stable.update(feature, old_target)
        adaptive.update(feature, old_target)

        stable.update(feature, new_target)
        adaptive.update(feature, new_target, forgetting_factor=0.25)

        stable_scores = stable.scores(feature)[0]
        adaptive_scores = adaptive.scores(feature)[0]
        self.assertGreater(adaptive_scores[1], adaptive_scores[0])
        self.assertGreater(
            adaptive_scores[1] - adaptive_scores[0],
            stable_scores[1] - stable_scores[0],
        )

    def test_forgetting_factor_is_validated(self) -> None:
        head = AnalyticActionHead.empty(1, 1)
        with self.assertRaisesRegex(ValueError, "Forgetting factor"):
            head.update(
                np.array([[1.0]]),
                np.array([[1.0]]),
                forgetting_factor=0.0,
            )

    def test_batch_update_with_no_forgetting_matches_joint_ridge(self) -> None:
        first_features = np.array([[1.0, 0.5], [-0.25, 1.0]])
        first_targets = np.array([[1.0, 0.0], [0.0, 1.0]])
        second_features = np.array([[0.75, -0.5], [0.25, 0.8]])
        second_targets = np.array([[0.8, 0.2], [0.1, 0.9]])
        incremental = AnalyticActionHead.fit(
            first_features, first_targets, ridge=0.3
        )

        incremental.update_batch(second_features, second_targets)
        joint = AnalyticActionHead.fit(
            np.concatenate([first_features, second_features]),
            np.concatenate([first_targets, second_targets]),
            ridge=0.3,
        )

        np.testing.assert_allclose(incremental.weights, joint.weights, atol=1e-10)
        np.testing.assert_allclose(
            incremental.precision, joint.precision, atol=1e-10
        )

    def test_batch_forgetting_is_invariant_to_row_order(self) -> None:
        initial_features = np.array([[1.0, 0.5], [-0.25, 1.0]])
        initial_targets = np.array([[1.0, 0.0], [0.0, 1.0]])
        update_features = np.array([[0.75, -0.5], [0.25, 0.8], [-0.4, 0.2]])
        update_targets = np.array([[0.8, 0.2], [0.1, 0.9], [0.3, 0.7]])
        forward = AnalyticActionHead.fit(
            initial_features, initial_targets, ridge=0.3
        )
        reverse = AnalyticActionHead.fit(
            initial_features, initial_targets, ridge=0.3
        )

        forward.update_batch(
            update_features, update_targets, forgetting_factor=0.5
        )
        reverse.update_batch(
            update_features[::-1], update_targets[::-1], forgetting_factor=0.5
        )

        np.testing.assert_allclose(forward.weights, reverse.weights, atol=1e-10)
        np.testing.assert_allclose(forward.precision, reverse.precision, atol=1e-10)

    def test_masked_prediction_excludes_retired_output(self) -> None:
        head = AnalyticActionHead(
            weights=np.array([[3.0, 2.0, 1.0]]),
            precision=np.eye(1),
            ridge=1.0,
        )
        features = np.array([[1.0]])

        prediction = head.predict(features, allowed_indices=(1, 2))

        self.assertEqual(int(prediction[0]), 1)
        with self.assertRaisesRegex(ValueError, "At least one"):
            head.predict(features, allowed_indices=())

    def test_semantic_prior_fit_matches_recursive_residual_updates(self) -> None:
        features = np.array([[1.0, 0.5], [-0.25, 1.0], [0.75, -0.5]])
        targets = np.array([[1.0, 0.0], [0.0, 1.0], [0.8, 0.2]])
        prior = np.array([[0.2, -0.1], [0.4, 0.3]])

        batch = AnalyticActionHead.fit(
            features,
            targets,
            ridge=0.3,
            prior_weights=prior,
        )
        recursive = AnalyticActionHead.empty(
            2,
            2,
            ridge=0.3,
            prior_weights=prior,
        )
        recursive.update(features, targets)

        np.testing.assert_allclose(recursive.weights, batch.weights, atol=1e-10)

    def test_semantic_prior_shape_is_validated(self) -> None:
        with self.assertRaisesRegex(ValueError, "Prior weights"):
            AnalyticActionHead.empty(
                2,
                3,
                prior_weights=np.zeros((2, 2)),
            )

    def test_prefix_targets_preserve_multiple_valid_next_actions(self) -> None:
        targets = build_prefix_targets(
            [["search", "book"], ["search", "compare", "book"]],
            weights=[2.0, 1.0],
        )
        by_prefix = {target.prefix: target for target in targets}
        self.assertEqual(
            by_prefix[()].next_action_probabilities,
            {"search": 1.0},
        )
        self.assertEqual(
            by_prefix[("search",)].next_action_probabilities,
            {"book": 2.0 / 3.0, "compare": 1.0 / 3.0},
        )
        self.assertEqual(
            by_prefix[("search", "book")].next_action_probabilities,
            {"<END_PIPELINE>": 1.0},
        )

    def test_family_split_keeps_variants_together(self) -> None:
        task_ids = ["a", "a_alt", "b", "c"]
        families = {"a": "family-a", "a_alt": "family-a", "b": "b", "c": "c"}
        train, heldout = _split_task_ids(task_ids, families, 0.34, seed=0)
        self.assertFalse(set(train) & set(heldout))
        self.assertEqual("a" in train, "a_alt" in train)

    def test_three_way_split_keeps_all_families_disjoint(self) -> None:
        task_ids = ["a", "a_alt", "b", "c", "d", "e"]
        families = {
            "a": "a",
            "a_alt": "a",
            "b": "b",
            "c": "c",
            "d": "d",
            "e": "e",
        }

        train, validation, heldout = _split_task_ids_three_way(
            task_ids, families, 0.2, 0.2, seed=7
        )
        split_families = [
            {families[task_id] for task_id in split}
            for split in (train, validation, heldout)
        ]

        self.assertTrue(all(split_families))
        self.assertFalse(split_families[0] & split_families[1])
        self.assertFalse(split_families[0] & split_families[2])
        self.assertFalse(split_families[1] & split_families[2])
        self.assertEqual(sorted(train + validation + heldout), sorted(task_ids))

    def test_three_way_split_rejects_exhausting_training_fraction(self) -> None:
        with self.assertRaisesRegex(ValueError, "sum to less than 1"):
            _split_task_ids_three_way(
                ["a", "b"], {"a": "a", "b": "b"}, 0.5, 0.5, 0
            )


if __name__ == "__main__":
    unittest.main()
