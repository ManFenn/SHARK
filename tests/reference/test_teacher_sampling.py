import unittest

from cag.planning.teacher_sampling import (
    add_diversity_context,
    add_outcome_context,
    build_teacher_prompt,
    parse_teacher_pipeline,
    render_candidate_guidance,
)
from evaluate_teacher_pipelines import (
    _deduplicate_candidates,
    _prior_pipeline_keys,
    planned_execution_metrics,
    prepare_execution_result,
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


if __name__ == "__main__":
    unittest.main()
