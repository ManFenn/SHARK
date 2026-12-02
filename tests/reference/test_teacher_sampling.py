import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from cag.planning.teacher_sampling import (
    add_diversity_context,
    add_outcome_context,
    build_candidate_scoring_prompt,
    build_teacher_prompt,
    parse_candidate_scores,
    parse_teacher_pipeline,
    render_candidate_guidance,
    softmax_candidate_weights,
)
from evaluate_teacher_pipelines import (
    _deduplicate_candidates,
    _prior_pipeline_keys,
    planned_execution_metrics,
    prepare_execution_result,
)
from score_teacher_pipeline_candidates import (
    candidate_plans,
    load_sampled_pipelines,
    order_candidates,
)


class TeacherSamplingTest(unittest.TestCase):
    def test_parses_fenced_json_and_rejects_unknown_skills(self) -> None:
        pipeline = parse_teacher_pipeline(
            '```json\n{"pipeline": ["lookup", "update"]}\n```',
            {"lookup", "update"},
        )
        self.assertEqual(pipeline, ["lookup", "update"])
        with self.assertRaisesRegex(ValueError, "unknown"):
            parse_teacher_pipeline('{"pipeline": ["invented"]}', {"lookup"})

    def test_prompt_and_renderer_name_the_available_pipeline(self) -> None:
        messages = build_teacher_prompt("do it", ["lookup", "update"])
        self.assertIn("lookup, update", messages[1]["content"])
        guidance = render_candidate_guidance(["lookup", "update"])
        self.assertIn("lookup -> update", guidance)
        self.assertIn("Never pass JSON null", guidance)
        self.assertIn("never rename or pluralize", guidance)
        self.assertIn("fully evaluated JSON literal", guidance)

    def test_candidate_guidance_styles_preserve_pipeline_and_softness(self) -> None:
        for style in (
            "guarded-stop",
            "guarded-reassess",
            "guarded-soft",
            "full-plan-prior",
            "toolhop-soft",
            "adaptive",
        ):
            guidance = render_candidate_guidance(["lookup", "update"], style=style)
            self.assertIn("lookup -> update", guidance)
            self.assertIn("non-binding", guidance)

        with self.assertRaisesRegex(ValueError, "Unknown candidate guidance style"):
            render_candidate_guidance(["lookup"], style="invalid")

    def test_contract_aware_prompt_includes_parameter_schema(self) -> None:
        messages = build_teacher_prompt(
            "do it",
            ["lookup"],
            {
                "lookup": {
                    "name": "lookup",
                    "parameters": {"required": ["query"]},
                }
            },
        )
        self.assertIn("Skill contracts", messages[1]["content"])
        self.assertIn("query", messages[1]["content"])

    def test_dependency_aware_prompt_requests_operational_prerequisites(self) -> None:
        messages = build_teacher_prompt(
            "turn on wifi",
            ["get_low_battery_mode_status", "set_wifi_status"],
            dependency_aware=True,
        )
        self.assertIn("state inspection and repair", messages[0]["content"])
        self.assertIn("permission preconditions", messages[0]["content"])

    def test_candidate_deduplication_preserves_first_sample(self) -> None:
        rows = [
            {"task_id": "a", "sample_index": 0, "pipeline": ["x"], "status": "ok"},
            {"task_id": "a", "sample_index": 1, "pipeline": ["x"], "status": "ok"},
            {"task_id": "a", "sample_index": 2, "pipeline": ["y"], "status": "ok"},
        ]
        unique, duplicate_of = _deduplicate_candidates(rows)
        self.assertEqual([row["sample_index"] for row in unique], [0, 2])
        self.assertEqual(duplicate_of[("a", 1)], 0)

    def test_prior_pipeline_keys_exclude_failed_and_empty_rows(self) -> None:
        keys = _prior_pipeline_keys(
            [
                {
                    "task_id": "task",
                    "pipeline": ["a"],
                    "execution_status": "ok",
                },
                {
                    "task_id": "task",
                    "pipeline": ["b"],
                    "execution_status": "error",
                },
                {"task_id": "task", "pipeline": []},
            ]
        )

        self.assertEqual(keys, {("task", ("a",))})

    def test_sequential_diversity_prompt_lists_previous_pipelines(self) -> None:
        messages = build_teacher_prompt("do it", ["x", "y"])
        diversified = add_diversity_context(messages, [["x"], ["y"]])
        self.assertNotEqual(diversified[-1]["content"], messages[-1]["content"])
        self.assertIn("Previously proposed", diversified[-1]["content"])

    def test_outcome_context_deduplicates_and_reports_executor_reward(self) -> None:
        messages = build_teacher_prompt("do it", ["x", "y"])
        diversified = add_outcome_context(
            messages,
            [
                {"pipeline": ["x"], "similarity": 0.2},
                {"pipeline": ["x"], "similarity": 0.7},
                {"pipeline": ["y"], "similarity": 1.0},
            ],
        )
        content = diversified[-1]["content"]
        self.assertIn("target-executor rewards", content)
        self.assertEqual(content.count('"pipeline": ["x"]'), 1)
        self.assertIn('"reward": 0.7', content)

    def test_candidate_scores_are_parsed_and_normalized(self) -> None:
        scores = parse_candidate_scores(
            '```json\n{"scores":[{"id":1,"overall":0.2},'
            '{"id":0,"overall":0.8}]}\n```',
            candidate_count=2,
        )
        weights = softmax_candidate_weights(scores, temperature=0.2)

        self.assertEqual(scores, [0.8, 0.2])
        self.assertAlmostEqual(sum(weights), 1.0)
        self.assertGreater(weights[0], weights[1])

    def test_planned_execution_metrics_track_terminal_success(self) -> None:
        metrics = planned_execution_metrics(
            ["lookup", "update"],
            {
                "executed_raw_pipeline": ["lookup", "update"],
                "executed_successful_pipeline": ["lookup"],
            },
        )

        self.assertEqual(metrics["planned_action_attempted_fraction"], 1.0)
        self.assertEqual(metrics["planned_action_succeeded_fraction"], 0.5)
        self.assertTrue(metrics["planned_terminal_action_attempted"])
        self.assertFalse(metrics["planned_terminal_action_succeeded"])

    def test_execution_result_drops_stale_source_outcomes(self) -> None:
        result = prepare_execution_result(
            {
                "task_id": "task",
                "pipeline": ["lookup"],
                "status": "ok",
                "model": "teacher",
                "similarity": 1.0,
                "verified_success": True,
                "tool_calls": [{"name": "stale"}],
            },
            executor_model="executor",
            condition="candidate",
        )

        self.assertEqual(result["model"], "executor")
        self.assertEqual(result["source_model"], "teacher")
        self.assertNotIn("similarity", result)
        self.assertNotIn("verified_success", result)
        self.assertNotIn("tool_calls", result)

    def test_candidate_score_prompt_and_plan_deduplication(self) -> None:
        candidates = candidate_plans(["lookup", "book"], ["lookup", "book"])
        messages = build_candidate_scoring_prompt(
            "book it",
            [candidate["pipeline"] for candidate in candidates],
            [{"name": "lookup"}, {"name": "book"}],
        )

        self.assertEqual(candidates[0]["sources"], ["acil", "gold_anchor"])
        self.assertIn('"pipeline":["lookup","book"]', messages[1]["content"])
        self.assertIn("latest unresolved user request", messages[0]["content"])
        self.assertIn("not actions to repeat", messages[0]["content"])
        self.assertIn("parameter semantics", messages[0]["content"])

    def test_on_policy_candidates_are_deduplicated_with_controls(self) -> None:
        candidates = candidate_plans(
            None,
            ["gold"],
            [["sampled"], ["sampled"], ["gold"]],
        )

        self.assertEqual(
            [candidate["pipeline"] for candidate in candidates],
            [["sampled"], ["gold"], []],
        )
        self.assertEqual(
            candidates[1]["sources"], ["on_policy_2", "gold_anchor"]
        )
        no_gold = candidate_plans(
            None, ["gold"], [["sampled"]], include_gold=False
        )
        self.assertEqual(
            [candidate["pipeline"] for candidate in no_gold], [["sampled"], []]
        )

    def test_loads_unique_pipelines_from_policy_samples(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            paths = []
            for index, pipeline in enumerate((["a"], ["b"], ["a"])):
                path = root / f"sample-{index}.json"
                path.write_text(
                    json.dumps(
                        {
                            "traces": {
                                "train": {"task:turn-0": {"pipeline": pipeline}}
                            }
                        }
                    ),
                    encoding="utf-8",
                )
                paths.append(path)

            sampled = load_sampled_pipelines(paths)

        self.assertEqual(sampled["task:turn-0"], [["a"], ["b"]])

    def test_candidate_order_is_reproducibly_randomized(self) -> None:
        candidates = [
            {"sources": [str(index)], "pipeline": [str(index)]}
            for index in range(8)
        ]

        first = order_candidates(candidates, "task-a", seed=7)
        repeated = order_candidates(candidates, "task-a", seed=7)
        other = order_candidates(candidates, "task-b", seed=7)

        self.assertEqual(first, repeated)
        self.assertNotEqual(first, candidates)
        self.assertNotEqual(first, other)
        self.assertEqual(candidates[0]["pipeline"], ["0"])

    def test_candidate_score_parser_rejects_missing_id(self) -> None:
        with self.assertRaisesRegex(ValueError, "every candidate"):
            parse_candidate_scores(
                '{"scores":[{"id":0,"overall":0.8}]}', candidate_count=2
            )


if __name__ == "__main__":
    unittest.main()
