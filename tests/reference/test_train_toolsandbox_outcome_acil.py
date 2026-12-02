import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from cag.model.action_tokens import ActionTokenRegistry
from cag.model.analytic_action_head import AnalyticActionHead
from train_toolsandbox_outcome_acil import (
    available_tool_names,
    build_outcome_prefix_examples,
    load_teacher_pipeline_scores,
    load_parent_action_head,
    normalize_all_tools_task_id,
    pipeline_weights,
    sha256_file,
    shape_outcome_reward,
    split_evaluations,
)


class TrainToolsandboxOutcomeAcilTest(unittest.TestCase):
    def test_loads_a_protocol_matched_parent_head(self) -> None:
        registry = ActionTokenRegistry.from_skills(["a", "b"])
        with TemporaryDirectory() as directory:
            parent = Path(directory)
            AnalyticActionHead.empty(3, len(registry.actions), 0.1).save(
                str(parent / "action_head.npz")
            )
            registry.save(parent / "action_registry.json")
            (parent / "metrics.json").write_text(
                json.dumps(
                    {
                        "head_type": "analytic",
                        "feature_prompt": "routing",
                        "feature_layer": -1,
                        "feature_pooling": "last",
                    }
                ),
                encoding="utf-8",
            )

            head, provenance = load_parent_action_head(
                parent,
                registry=registry,
                ridge=0.1,
                feature_prompt="routing",
                feature_layer=-1,
                feature_pooling="last",
            )

        self.assertEqual(head.weights.shape, (3, len(registry.actions)))
        self.assertIn("head_sha256", provenance)

    def test_sha256_file_tracks_exact_input_bytes(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "input.jsonl"
            path.write_bytes(b"acil\n")

            self.assertEqual(
                sha256_file(path),
                "9b0a30be319cd047e7bb6faad2b18f98757c954e838046b24f3484f83d0c0610",
            )

    def test_all_tools_task_id_normalization_is_idempotent(self) -> None:
        self.assertEqual(normalize_all_tools_task_id("task"), "task_all_tools")
        self.assertEqual(
            normalize_all_tools_task_id("task_all_tools"), "task_all_tools"
        )

    def test_structured_bfcl_tool_contract_names_are_supported(self) -> None:
        self.assertEqual(
            available_tool_names(
                {"available_tools": [{"name": "search"}, {"name": "send"}]}
            ),
            {"search", "send"},
        )

    def test_outcome_weights_form_multi_solution_prefix_targets(self) -> None:
        registry = ActionTokenRegistry.from_skills(["a", "b", "c"])
        guidance = {
            "task_all_tools": {
                "task_text": "solve it",
                "available_tools": ["a", "b", "c"],
            }
        }
        evaluations = [
            {
                "task_id": "task_all_tools",
                "status": "ok",
                "execution_status": "ok",
                "pipeline": ["a", "c"],
                "similarity": 1.0,
            },
            {
                "task_id": "task_all_tools",
                "status": "ok",
                "execution_status": "ok",
                "pipeline": ["b", "c"],
                "similarity": 0.5,
            },
            {
                "task_id": "task_all_tools",
                "status": "ok",
                "execution_status": "ok",
                "pipeline": ["c"],
                "similarity": 0.0,
            },
        ]

        examples, diagnostics = build_outcome_prefix_examples(
            evaluations,
            guidance,
            registry,
            reward_field="similarity",
            minimum_reward=1e-8,
        )

        root = next(row for row in examples if not row["prefix"])
        self.assertAlmostEqual(root["next_action_probabilities"]["a"], 2.0 / 3.0)
        self.assertAlmostEqual(root["next_action_probabilities"]["b"], 1.0 / 3.0)
        self.assertNotIn("c", root["next_action_probabilities"])
        self.assertEqual(diagnostics["task_all_tools"]["positive_pipelines"], 2)

    def test_rejects_unavailable_teacher_action(self) -> None:
        registry = ActionTokenRegistry.from_skills(["a", "b"])
        with self.assertRaisesRegex(ValueError, "unavailable"):
            build_outcome_prefix_examples(
                [
                    {
                        "task_id": "task_all_tools",
                        "status": "ok",
                        "execution_status": "ok",
                        "pipeline": ["b"],
                        "similarity": 1.0,
                    }
                ],
                {
                    "task_all_tools": {
                        "task_text": "solve it",
                        "available_tools": ["a"],
                    }
                },
                registry,
                reward_field="similarity",
                minimum_reward=0.0,
            )

    def test_accepts_normalized_rollout_without_sampler_status_fields(self) -> None:
        registry = ActionTokenRegistry.from_skills(["a"])

        examples, diagnostics = build_outcome_prefix_examples(
            [
                {
                    "task_id": "task_all_tools",
                    "pipeline": ["a"],
                    "similarity": 0.5,
                }
            ],
            {
                "task_all_tools": {
                    "task_text": "solve it",
                    "available_tools": ["a"],
                }
            },
            registry,
            reward_field="similarity",
            minimum_reward=0.0,
        )

        self.assertEqual(len(examples), 2)
        self.assertEqual(diagnostics["task_all_tools"]["reward_mass"], 0.5)

    def test_reward_posterior_prefers_quality_over_raw_variant_mass(self) -> None:
        pipelines, weights = pipeline_weights(
            "task",
            {("best",): 0.8, ("low-a",): 0.5, ("low-b",): 0.5},
            weighting="reward-posterior",
            reward_temperature=0.1,
            teacher_scores=None,
            teacher_prior_scale=0.0,
        )

        by_pipeline = dict(zip(pipelines, weights, strict=True))
        self.assertGreater(by_pipeline[("best",)], 0.7)
        self.assertAlmostEqual(sum(weights), 1.0)

    def test_positive_uniform_filters_failures_without_reward_weighting(self) -> None:
        registry = ActionTokenRegistry.from_skills(["a", "b", "bad"])
        examples, diagnostics = build_outcome_prefix_examples(
            [
                {
                    "task_id": "task_all_tools",
                    "pipeline": ["a"],
                    "similarity": 1.0,
                },
                {
                    "task_id": "task_all_tools",
                    "pipeline": ["b"],
                    "similarity": 0.2,
                },
                {
                    "task_id": "task_all_tools",
                    "pipeline": ["bad"],
                    "similarity": 0.0,
                },
            ],
            {
                "task_all_tools": {
                    "task_text": "solve it",
                    "available_tools": ["a", "b", "bad"],
                }
            },
            registry,
            reward_field="similarity",
            minimum_reward=1e-8,
            pipeline_weighting="positive-uniform",
        )

        root = next(row for row in examples if not row["prefix"])
        self.assertEqual(root["next_action_probabilities"], {"a": 0.5, "b": 0.5})
        self.assertEqual(diagnostics["task_all_tools"]["positive_pipelines"], 2)

    def test_uniform_all_retains_failed_candidate_as_supervision(self) -> None:
        pipelines, weights = pipeline_weights(
            "task",
            {("successful",): 1.0, ("failed",): 0.0},
            weighting="uniform-all",
            reward_temperature=0.2,
            teacher_scores=None,
            teacher_prior_scale=0.0,
        )

        self.assertEqual(set(pipelines), {("successful",), ("failed",)})
        self.assertEqual(weights, [1.0, 1.0])

    def test_teacher_prior_breaks_equal_reward_tie(self) -> None:
        pipelines, weights = pipeline_weights(
            "task",
            {("partial",): 0.5, ("complete",): 0.5},
            weighting="reward-posterior",
            reward_temperature=0.2,
            teacher_scores={
                ("task", ("partial",)): 0.1,
                ("task", ("complete",)): 0.9,
            },
            teacher_prior_scale=4.0,
        )

        by_pipeline = dict(zip(pipelines, weights, strict=True))
        self.assertGreater(by_pipeline[("complete",)], 0.95)

    def test_posterior_keeps_execution_error_as_zero_reward_control(self) -> None:
        registry = ActionTokenRegistry.from_skills(["good", "bad"])
        examples, diagnostics = build_outcome_prefix_examples(
            [
                {
                    "task_id": "task_all_tools",
                    "pipeline": ["good"],
                    "similarity": 0.8,
                    "execution_status": "ok",
                },
                {
                    "task_id": "task_all_tools",
                    "pipeline": ["bad"],
                    "similarity": 1.0,
                    "execution_status": "error",
                },
            ],
            {
                "task_all_tools": {
                    "task_text": "solve it",
                    "available_tools": ["good", "bad"],
                }
            },
            registry,
            reward_field="similarity",
            minimum_reward=0.0,
            pipeline_weighting="reward-posterior",
            reward_temperature=0.1,
        )

        root = next(row for row in examples if not row["prefix"])
        self.assertGreater(root["next_action_probabilities"]["good"], 0.99)
        self.assertEqual(diagnostics["task_all_tools"]["minimum_reward"], 0.0)

    def test_teacher_score_loader_rejects_gold_anchored_rows(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "scores.jsonl"
            path.write_text(
                json.dumps(
                    {
                        "task_id": "task",
                        "status": "ok",
                        "teacher_score_role": "sequence_prior_only",
                        "gold_anchor_included": True,
                        "candidates": [{"pipeline": ["a"]}],
                        "scores": [0.8],
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "gold pipeline"):
                load_teacher_pipeline_scores(path)

    def test_reward_shaping_combines_quality_validity_and_completion(self) -> None:
        reward = shape_outcome_reward(
            0.8,
            {
                "executed_tool_calls": [{}, {}],
                "failed_tool_call_count": 1,
                "planned_terminal_action_succeeded": True,
            },
            reward_power=2.0,
            failed_tool_call_penalty=0.2,
            terminal_success_bonus=0.3,
            full_success_bonus=1.0,
        )

        self.assertAlmostEqual(reward, 0.84)

    def test_validity_reward_fails_closed_without_current_trace(self) -> None:
        with self.assertRaisesRegex(ValueError, "enriched execution traces"):
            shape_outcome_reward(
                0.5,
                {},
                reward_power=1.0,
                failed_tool_call_penalty=0.1,
                terminal_success_bonus=0.0,
                full_success_bonus=0.0,
            )

    def test_heldout_tasks_are_generated_but_excluded_from_training(self) -> None:
        evaluations = [
            {"task_id": "train_all_tools", "pipeline": ["a"]},
            {"task_id": "heldout_all_tools", "pipeline": ["b"]},
        ]

        training, all_ids, training_ids, heldout_ids = split_evaluations(
            evaluations, ["heldout"]
        )

        self.assertEqual([row["task_id"] for row in training], ["train_all_tools"])
        self.assertEqual(all_ids, ["heldout_all_tools", "train_all_tools"])
        self.assertEqual(training_ids, ["train_all_tools"])
        self.assertEqual(heldout_ids, ["heldout_all_tools"])

    def test_unknown_heldout_task_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "absent"):
            split_evaluations(
                [{"task_id": "train_all_tools", "pipeline": ["a"]}],
                ["missing"],
            )


if __name__ == "__main__":
    unittest.main()
