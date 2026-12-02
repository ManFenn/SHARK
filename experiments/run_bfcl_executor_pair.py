#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any, Mapping
from urllib.request import Request, urlopen

from cag.execution.bfcl_guidance import (
    append_cursor_system_message,
    advance_pipeline_cursor,
    advance_cursor_if_prefix_aligned,
    inject_action_guidance,
    inject_awm_memory,
    inject_text_guidance,
    reorder_tool_schemas,
    select_conversation_ids,
    validate_awm_turn_messages,
    validate_cursor_prompt_boundary,
)
from cag.planning.awm_baseline import render_awm_memory


NO_GUIDANCE_MODEL = "CAG/Qwen3-8B-FC-NoGuidance"
ACIL_GUIDANCE_MODEL = "CAG/Qwen3-8B-FC-ACILGuidance"
ORACLE_GUIDANCE_MODEL = "CAG/Qwen3-8B-FC-OracleGuidance"
ACIL_FIRST_ACTION_MODEL = "CAG/Qwen3-8B-FC-ACILFirstActionPrior"
ORACLE_FIRST_ACTION_MODEL = "CAG/Qwen3-8B-FC-OracleFirstActionPrior"
ACIL_FULL_PLAN_PRIOR_MODEL = "CAG/Qwen3-8B-FC-ACILFullPlanPrior"
ORACLE_FULL_PLAN_PRIOR_MODEL = "CAG/Qwen3-8B-FC-OracleFullPlanPrior"
ACIL_STEPWISE_CURSOR_MODEL = "CAG/Qwen3-8B-FC-ACILStepwiseCursor"
ORACLE_STEPWISE_CURSOR_MODEL = "CAG/Qwen3-8B-FC-OracleStepwiseCursor"
ACIL_SCHEMA_ORDER_MODEL = "CAG/Qwen3-8B-FC-ACILSchemaOrderPrior"
ORACLE_SCHEMA_ORDER_MODEL = "CAG/Qwen3-8B-FC-OracleSchemaOrderPrior"
ACIL_GATED_CURSOR_MODEL = "CAG/Qwen3-8B-FC-ACILGatedCursor"
ORACLE_GATED_CURSOR_MODEL = "CAG/Qwen3-8B-FC-OracleGatedCursor"
AWM_MEMORY_MODEL = "CAG/Qwen3-8B-FC-AgentWorkflowMemory"

HANDLER_PROFILE_QWEN = "qwen-fc"
HANDLER_PROFILE_PHI4_MINI = "phi4-mini-fc"
HANDLER_PROFILE_GRANITE4 = "granite4-fc"
HANDLER_PROFILE_LLAMA3 = "llama3-fc"
MODEL_IDENTITY_SCHEME = "config-plus-safetensors-edges-v2"
MODEL_IDENTITY_EDGE_BYTES = 1024 * 1024


def uses_prompting_completion(handler_profile: str) -> bool:
    return handler_profile in {
        HANDLER_PROFILE_QWEN,
        HANDLER_PROFILE_PHI4_MINI,
        HANDLER_PROFILE_GRANITE4,
        HANDLER_PROFILE_LLAMA3,
    }


def registry_model_names(handler_profile: str) -> dict[str, str]:
    if handler_profile == HANDLER_PROFILE_QWEN:
        prefix = "CAG/Qwen3-8B-FC"
    elif handler_profile == HANDLER_PROFILE_PHI4_MINI:
        prefix = "CAG/Phi4Mini-FC"
    elif handler_profile == HANDLER_PROFILE_GRANITE4:
        prefix = "CAG/Granite4-FC"
    elif handler_profile == HANDLER_PROFILE_LLAMA3:
        prefix = "CAG/Llama3-FC"
    else:
        raise ValueError(f"Unsupported handler profile: {handler_profile}")
    return {
        "no_guidance": f"{prefix}-NoGuidance",
        "acil_full_pipeline": f"{prefix}-ACILGuidance",
        "oracle_full_pipeline": f"{prefix}-OracleGuidance",
        "acil_first_action": f"{prefix}-ACILFirstActionPrior",
        "oracle_first_action": f"{prefix}-OracleFirstActionPrior",
        "acil_full_plan_prior": f"{prefix}-ACILFullPlanPrior",
        "random_full_plan_prior": f"{prefix}-MatchedRandomFullPlanPrior",
        "self_plan_full_plan_prior": f"{prefix}-SelfPlanFullPlanPrior",
        "oracle_full_plan_prior": f"{prefix}-OracleFullPlanPrior",
        "acil_stepwise_cursor": f"{prefix}-ACILStepwiseCursor",
        "oracle_stepwise_cursor": f"{prefix}-OracleStepwiseCursor",
        "acil_schema_order_prior": f"{prefix}-ACILSchemaOrderPrior",
        "oracle_schema_order_prior": f"{prefix}-OracleSchemaOrderPrior",
        "acil_gated_cursor": f"{prefix}-ACILGatedCursor",
        "oracle_gated_cursor": f"{prefix}-OracleGatedCursor",
        "awm": f"{prefix}-AgentWorkflowMemory",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bfcl-root", type=Path, required=True)
    parser.add_argument("--metrics", type=Path)
    parser.add_argument(
        "--metrics-pipelines-key",
        default="generated_pipelines",
        help=(
            "Dotted JSON path containing generated pipelines. The evaluation "
            "split is unwrapped when present; default: generated_pipelines"
        ),
    )
    parser.add_argument("--pipeline-data", type=Path)
    parser.add_argument(
        "--external-method",
        help="Method key in external continual-plan JSONL predictions",
    )
    parser.add_argument("--awm-memory", type=Path)
    parser.add_argument(
        "--guidance-kind",
        choices=(
            "acil",
            "oracle",
            "random",
            "self-plan",
            "awm",
            "external",
            "external-text",
        ),
        default="acil",
    )
    parser.add_argument(
        "--render-mode",
        choices=(
            "full-pipeline",
            "first-action",
            "full-plan-prior",
            "stepwise-cursor",
            "schema-order-prior",
            "gated-cursor",
        ),
        default="full-pipeline",
    )
    parser.add_argument(
        "--evaluation-split",
        choices=("train", "validation", "heldout"),
        default="heldout",
    )
    parser.add_argument(
        "--continual-manifest",
        type=Path,
        help="Optional continual manifest used to filter function schemas by phase",
    )
    parser.add_argument(
        "--continual-phase",
        type=int,
        help="Phase index in --continual-manifest",
    )
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument(
        "--handler-profile",
        choices=(
            HANDLER_PROFILE_QWEN,
            HANDLER_PROFILE_PHI4_MINI,
            HANDLER_PROFILE_GRANITE4,
            HANDLER_PROFILE_LLAMA3,
        ),
        default=HANDLER_PROFILE_QWEN,
        help="BFCL model-native prompting and decoding profile",
    )
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--score-dir", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--reuse-baseline-run", type=Path)
    parser.add_argument(
        "--selection-summary",
        type=Path,
        help="Optional JSON file with an explicit selected_ids list",
    )
    parser.add_argument(
        "--selection-id",
        help="Run one conversation from --selection-summary for interleaved A/B replay",
    )
    parser.add_argument("--sample-count", type=int, default=5)
    parser.add_argument("--sample-seed", type=int, default=20260716)
    parser.add_argument(
        "--decode-seed",
        type=int,
        help="Stable completion seed; also enables formatted-prompt hash logs",
    )
    parser.add_argument("--temperature", type=float, default=0.001)
    parser.add_argument("--num-threads", type=int, default=1)
    parser.add_argument("--server-max-new-tokens", type=int, default=4096)
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument(
        "--allow-inference-errors",
        action="store_true",
        help="Count inference-error samples as failures instead of aborting the run",
    )
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument(
        "--baseline-only",
        action="store_true",
        help="Generate and score only stochastic no-guidance trajectories",
    )
    parser.add_argument(
        "--endpoint", default=os.getenv("REMOTE_OPENAI_BASE_URL", "http://127.0.0.1:8020/v1")
    )
    parser.add_argument("--api-key", default=os.getenv("REMOTE_OPENAI_API_KEY", "EMPTY"))
    args = parser.parse_args()
    if args.num_threads <= 0:
        parser.error("--num-threads must be positive")
    if (args.continual_manifest is None) != (args.continual_phase is None):
        parser.error("--continual-manifest and --continual-phase must be used together")
    if (
        args.handler_profile == HANDLER_PROFILE_PHI4_MINI
        and args.render_mode
        in {"stepwise-cursor", "schema-order-prior", "gated-cursor"}
    ):
        parser.error(
            "phi4-mini-fc currently supports prompt-injected guidance modes only"
        )
    if (
        args.guidance_kind in {"random", "self-plan"}
        and args.render_mode != "full-plan-prior"
    ):
        parser.error("random and self-plan guidance use --render-mode full-plan-prior")
    if args.guidance_kind in {"external", "external-text"} and args.render_mode != "full-plan-prior":
        parser.error("external continual plans use --render-mode full-plan-prior")

    args.bfcl_root = args.bfcl_root.resolve()
    os.environ["BFCL_PROJECT_ROOT"] = str(args.bfcl_root)
    os.environ["REMOTE_OPENAI_BASE_URL"] = args.endpoint
    os.environ["REMOTE_OPENAI_API_KEY"] = args.api_key
    os.environ["REMOTE_OPENAI_TOKENIZER_PATH"] = str(args.model_path.resolve())
    if args.handler_profile == HANDLER_PROFILE_PHI4_MINI:
        os.environ["OPENAI_BASE_URL"] = args.endpoint
        os.environ["OPENAI_API_KEY"] = args.api_key
    sys.path.insert(0, str(args.bfcl_root))
    registry_names = registry_model_names(args.handler_profile)
    no_guidance_model = registry_names["no_guidance"]

    rendered_awm_memory = None
    generated_text_guidance = None
    if args.guidance_kind in {"acil", "random", "self-plan"}:
        if args.metrics is None:
            parser.error("--metrics is required for ACIL, random, or self-plan guidance")
        generated_pipelines = load_generated_pipelines(
            args.metrics,
            args.evaluation_split,
            key=args.metrics_pipelines_key,
        )
        if args.guidance_kind == "random":
            guided_model = registry_names["random_full_plan_prior"]
            guided_condition = "matched_random_full_plan_prior"
        elif args.guidance_kind == "self-plan":
            guided_model = registry_names["self_plan_full_plan_prior"]
            guided_condition = "self_plan_full_plan_prior"
        else:
            guided_model = {
                "full-pipeline": registry_names["acil_full_pipeline"],
                "first-action": registry_names["acil_first_action"],
                "full-plan-prior": registry_names["acil_full_plan_prior"],
                "stepwise-cursor": registry_names["acil_stepwise_cursor"],
                "schema-order-prior": registry_names["acil_schema_order_prior"],
                "gated-cursor": registry_names["acil_gated_cursor"],
            }[args.render_mode]
            guided_condition = {
                "full-pipeline": "acil_guidance",
                "first-action": "acil_first_action_prior",
                "full-plan-prior": "acil_full_plan_prior",
                "stepwise-cursor": "acil_stepwise_cursor",
                "schema-order-prior": "acil_schema_order_prior",
                "gated-cursor": "acil_gated_cursor",
            }[args.render_mode]
        guidance_source = args.metrics.resolve()
    elif args.guidance_kind == "oracle":
        if args.pipeline_data is None:
            parser.error("--pipeline-data is required for oracle guidance")
        generated_pipelines = {
            row["sample_id"]: row["pipeline"]
            for row in _read_jsonl(args.pipeline_data)
        }
        guided_model = {
            "full-pipeline": registry_names["oracle_full_pipeline"],
            "first-action": registry_names["oracle_first_action"],
            "full-plan-prior": registry_names["oracle_full_plan_prior"],
            "stepwise-cursor": registry_names["oracle_stepwise_cursor"],
            "schema-order-prior": registry_names["oracle_schema_order_prior"],
            "gated-cursor": registry_names["oracle_gated_cursor"],
        }[args.render_mode]
        guided_condition = {
            "full-pipeline": "oracle_guidance",
            "first-action": "oracle_first_action_prior",
            "full-plan-prior": "oracle_full_plan_prior",
            "stepwise-cursor": "oracle_stepwise_cursor",
            "schema-order-prior": "oracle_schema_order_prior",
            "gated-cursor": "oracle_gated_cursor",
        }[args.render_mode]
        guidance_source = args.pipeline_data.resolve()
    elif args.guidance_kind in {"external", "external-text"}:
        if args.pipeline_data is None:
            parser.error("--pipeline-data is required for external guidance")
        if not args.external_method:
            parser.error("--external-method is required for external guidance")
        if args.continual_phase is None:
            parser.error("external guidance requires --continual-phase")
        if args.guidance_kind == "external-text":
            generated_text_guidance = load_external_continual_guidance(
                args.pipeline_data,
                method=args.external_method,
                phase=args.continual_phase,
            )
            generated_pipelines = {
                sample_id: [] for sample_id in generated_text_guidance
            }
        else:
            generated_pipelines = load_external_continual_pipelines(
                args.pipeline_data,
                method=args.external_method,
                phase=args.continual_phase,
            )
        guided_model = registry_names["acil_full_plan_prior"]
        label = re.sub(r"[^a-z0-9]+", "_", args.external_method.lower()).strip("_")
        if not label:
            parser.error("--external-method has no usable label")
        guided_condition = f"{label}_full_plan_prior"
        guidance_source = args.pipeline_data.resolve()
    else:
        if args.awm_memory is None:
            parser.error("--awm-memory is required for AWM guidance")
        if args.selection_summary is None:
            parser.error("AWM guidance requires --selection-summary")
        if args.render_mode != "full-plan-prior":
            parser.error("AWM guidance uses --render-mode full-plan-prior")
        memory_artifact = _read_json(args.awm_memory)
        rendered_awm_memory = render_awm_memory(memory_artifact["workflows"])
        preselected_ids = selection_ids_from_summary(args.selection_summary)
        generated_pipelines = {
            f"{conversation_id}:turn-0": [] for conversation_id in preselected_ids
        }
        guided_model = registry_names["awm"]
        guided_condition = "awm_memory"
        guidance_source = args.awm_memory.resolve()
    if args.selection_summary is None:
        selected_ids = select_conversation_ids(
            generated_pipelines, args.sample_count, args.sample_seed
        )
    else:
        selection_ids = load_selected_conversation_ids(
            args.selection_summary, generated_pipelines
        )
        if args.selection_id is None:
            selected_ids = selection_ids
        elif args.selection_id not in selection_ids:
            parser.error("--selection-id is outside --selection-summary")
        else:
            selected_ids = [args.selection_id]
        if len(selected_ids) != args.sample_count:
            parser.error(
                "--sample-count must match selected_ids in --selection-summary"
            )

    from bfcl_eval._llm_response_generation import generate_results
    from bfcl_eval.constants.model_config import MODEL_CONFIG_MAPPING, ModelConfig
    from bfcl_eval.eval_checker.eval_runner import main as evaluate_results
    from bfcl_eval.model_handler.local_inference.granite_4 import Granite4FCHandler
    from bfcl_eval.model_handler.local_inference.llama import LlamaHandler
    from bfcl_eval.model_handler.local_inference.phi_fc import PhiFCHandler
    from bfcl_eval.model_handler.local_inference.qwen_fc import QwenFCHandler
    from bfcl_eval.utils import load_dataset_entry

    handler_class = {
        HANDLER_PROFILE_QWEN: QwenFCHandler,
        HANDLER_PROFILE_PHI4_MINI: PhiFCHandler,
        HANDLER_PROFILE_GRANITE4: Granite4FCHandler,
        HANDLER_PROFILE_LLAMA3: LlamaHandler,
    }[args.handler_profile]
    prompting_completion = uses_prompting_completion(args.handler_profile)

    if args.render_mode in {"stepwise-cursor", "gated-cursor"}:
        validate_cursor_prompt_boundary(
            lambda messages, functions: handler_class._format_prompt(
                None, messages, functions
            )
        )

    if prompting_completion:
        preprocess_method = "_pre_query_processing_prompting"
        add_first_method = "add_first_turn_message_prompting"
        add_next_method = "_add_next_turn_user_message_prompting"
        add_execution_method = "_add_execution_results_prompting"
        query_method = "_query_prompting"
    else:
        preprocess_method = "_pre_query_processing_FC"
        add_first_method = "add_first_turn_message_FC"
        add_next_method = "_add_next_turn_user_message_FC"
        add_execution_method = "_add_execution_results_FC"
        query_method = "_query_FC"
    original_preprocess = getattr(handler_class, preprocess_method)
    original_add_first = getattr(handler_class, add_first_method)
    original_add_next = getattr(handler_class, add_next_method)
    original_add_execution = getattr(handler_class, add_execution_method)
    original_query = getattr(handler_class, query_method)
    thread_state = threading.local()

    def initialize_seed_tracking(handler: Any, conversation_id: str) -> None:
        del handler
        thread_state.conversation_id = conversation_id
        thread_state.request_index = 0

    def seeded_preprocess(handler: Any, *values: Any) -> dict[str, Any]:
        test_entry = values[-1]
        initialize_seed_tracking(handler, str(test_entry["id"]))
        return original_preprocess(handler, *values)

    def seeded_query(
        handler: Any, inference_data: dict[str, Any]
    ) -> tuple[Any, float]:
        if prompting_completion:
            messages, history_repairs = normalize_qwen_history_for_prompt(
                inference_data["message"]
            )
            formatted_prompt = handler._format_prompt(
                messages, inference_data["function"]
            )
            if args.handler_profile == HANDLER_PROFILE_QWEN:
                formatted_prompt = configure_qwen_thinking(
                    formatted_prompt, disable_thinking=args.disable_thinking
                )
        else:
            messages = deepcopy(inference_data["message"])
            tools = deepcopy(inference_data["tools"])
            history_repairs = 0
            formatted_prompt = json.dumps(
                {"messages": messages, "tools": tools},
                ensure_ascii=True,
                separators=(",", ":"),
                sort_keys=True,
                default=str,
            )
        request_index = int(thread_state.request_index)
        request_seed = stable_decode_seed(
            int(args.decode_seed), str(thread_state.conversation_id), request_index
        )
        thread_state.request_index = request_index + 1
        prompt_sha256 = hashlib.sha256(formatted_prompt.encode("utf-8")).hexdigest()
        inference_data["inference_input_log"] = {
            "formatted_prompt": formatted_prompt,
            "prompt_sha256": prompt_sha256,
            "decode_seed": request_seed,
            "request_index": request_index,
            "turn_index": int(getattr(thread_state, "turn_index", -1)),
            "history_tool_call_repairs": history_repairs,
        }
        started = time.time()
        if prompting_completion:
            input_token_count = len(handler.tokenizer.tokenize(formatted_prompt))
            leftover_tokens_count = bounded_completion_tokens(
                handler.max_context_length,
                input_token_count,
                args.server_max_new_tokens,
            )
            extra_body = {}
            if hasattr(handler, "stop_token_ids"):
                extra_body["stop_token_ids"] = handler.stop_token_ids
            if hasattr(handler, "skip_special_tokens"):
                extra_body["skip_special_tokens"] = handler.skip_special_tokens
            kwargs = {
                "model": handler.model_path_or_id,
                "temperature": handler.temperature,
                "prompt": formatted_prompt,
                "max_tokens": leftover_tokens_count,
                "seed": request_seed,
                "timeout": 72000,
            }
            if extra_body:
                kwargs["extra_body"] = extra_body
            response = handler.client.completions.create(**kwargs)
        else:
            kwargs = {
                "model": str(args.model_path.resolve()),
                "temperature": handler.temperature,
                "messages": messages,
                "max_tokens": args.server_max_new_tokens,
                "seed": request_seed,
                "timeout": 72000,
            }
            if tools:
                kwargs["tools"] = tools
                kwargs["tool_choice"] = "auto"
            response = handler.client.chat.completions.create(**kwargs)
        return response, time.time() - started

    def guided_preprocess(handler: Any, *values: Any) -> dict[str, Any]:
        test_entry = values[-1]
        if args.guidance_kind == "awm":
            assert rendered_awm_memory is not None
            guided_entry = inject_awm_memory(test_entry, rendered_awm_memory)
        elif args.guidance_kind == "external-text":
            assert generated_text_guidance is not None
            guided_entry = inject_text_guidance(test_entry, generated_text_guidance)
        elif args.render_mode == "schema-order-prior":
            guided_entry = deepcopy(test_entry)
        else:
            injection_mode = (
                "first-action"
                if args.render_mode in {"stepwise-cursor", "gated-cursor"}
                else args.render_mode
            )
            guided_entry = inject_action_guidance(
                test_entry, generated_pipelines, render_mode=injection_mode
            )
        conversation_id = str(test_entry["id"])
        if args.decode_seed is not None:
            initialize_seed_tracking(handler, conversation_id)
        thread_state.pipelines = (
            [[] for _ in test_entry["question"]]
            if args.guidance_kind in {"awm", "external-text"}
            else [
                list(generated_pipelines[f"{conversation_id}:turn-{turn_idx}"])
                for turn_idx in range(len(test_entry["question"]))
            ]
        )
        thread_state.original_functions = deepcopy(guided_entry["function"])
        thread_state.turn_index = -1
        thread_state.cursor = 0
        thread_state.cursor_active = True
        test_entry.clear()
        test_entry.update(guided_entry)
        return original_preprocess(handler, *values)

    def guided_add_first(
        handler: Any,
        inference_data: dict[str, Any],
        first_turn_message: list[dict[str, Any]],
    ) -> dict[str, Any]:
        thread_state.turn_index = 0
        thread_state.cursor = 0
        thread_state.cursor_active = True
        inference_data = original_add_first(
            handler, inference_data, first_turn_message
        )
        if args.render_mode == "schema-order-prior":
            inference_data["function"] = reorder_tool_schemas(
                thread_state.original_functions, thread_state.pipelines[0]
            )
        return inference_data

    def guided_add_next(
        handler: Any,
        inference_data: dict[str, Any],
        user_message: list[dict[str, Any]],
    ) -> dict[str, Any]:
        thread_state.turn_index += 1
        thread_state.cursor = 0
        thread_state.cursor_active = True
        if args.guidance_kind == "awm":
            validate_awm_turn_messages(user_message)
        inference_data = original_add_next(handler, inference_data, user_message)
        if args.render_mode == "schema-order-prior":
            inference_data["function"] = reorder_tool_schemas(
                thread_state.original_functions,
                thread_state.pipelines[thread_state.turn_index],
            )
        return inference_data

    def guided_add_execution(
        handler: Any,
        inference_data: dict[str, Any],
        execution_results: list[str],
        model_response_data: dict[str, Any],
    ) -> dict[str, Any]:
        inference_data = original_add_execution(
            handler, inference_data, execution_results, model_response_data
        )
        pipeline = thread_state.pipelines[thread_state.turn_index]
        decoded_calls = model_response_data.get("model_responses_decoded", [])
        if args.render_mode == "gated-cursor":
            if not thread_state.cursor_active:
                return inference_data
            thread_state.cursor, aligned = advance_cursor_if_prefix_aligned(
                pipeline, thread_state.cursor, decoded_calls
            )
            if not aligned:
                thread_state.cursor_active = False
                return inference_data
        else:
            thread_state.cursor = advance_pipeline_cursor(
                pipeline, thread_state.cursor, decoded_calls
            )
        append_cursor_system_message(
            inference_data["message"], pipeline, thread_state.cursor
        )
        return inference_data

    profile_metadata = {
        HANDLER_PROFILE_QWEN: {
            "model_name": "Qwen/Qwen3-8B",
            "url": "https://huggingface.co/Qwen/Qwen3-8B",
            "org": "Qwen",
            "license": "apache-2.0",
        },
        HANDLER_PROFILE_PHI4_MINI: {
            "model_name": str(args.model_path.resolve()),
            "url": "https://huggingface.co/microsoft/Phi-4-mini-instruct",
            "org": "Microsoft",
            "license": "MIT",
        },
        HANDLER_PROFILE_GRANITE4: {
            "model_name": str(args.model_path.resolve()),
            "url": "https://huggingface.co/ibm-granite/granite-4.1-3b",
            "org": "IBM",
            "license": "apache-2.0",
        },
        HANDLER_PROFILE_LLAMA3: {
            "model_name": str(args.model_path.resolve()),
            "url": "https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct",
            "org": "Meta",
            "license": "llama3.2",
        },
    }[args.handler_profile]
    common_config = {
        **profile_metadata,
        "input_price": None,
        "output_price": None,
        "is_fc_model": True,
        "underscore_to_dot": False,
    }
    MODEL_CONFIG_MAPPING[no_guidance_model] = ModelConfig(
        display_name=f"{args.handler_profile}, no guidance",
        model_handler=handler_class,
        **common_config,
    )
    MODEL_CONFIG_MAPPING[guided_model] = ModelConfig(
        display_name=f"{args.handler_profile}, {args.guidance_kind} guidance",
        model_handler=handler_class,
        **common_config,
    )

    selected_entries = [
        entry
        for entry in load_dataset_entry("multi_turn_base")
        if entry["id"] in set(selected_ids)
    ]
    if {entry["id"] for entry in selected_entries} != set(selected_ids):
        raise ValueError("Selected split IDs do not exactly match official BFCL data")
    continual_schema_filter = None
    function_schema_filter_audit = None
    if args.continual_manifest is not None:
        assert args.continual_phase is not None
        original_function_counts = {
            str(entry["id"]): len(entry.get("function", []))
            for entry in selected_entries
        }
        active_tools, continual_schema_filter = load_continual_schema_filter(
            args.continual_manifest,
            args.continual_phase,
            args.evaluation_split,
            selected_ids,
        )
        selected_entries = [
            filter_entry_functions(entry, active_tools)
            for entry in selected_entries
        ]
        filtered_function_counts = {
            str(entry["id"]): len(entry["function"])
            for entry in selected_entries
        }
        function_schema_filter_audit = {
            "original_counts": original_function_counts,
            "filtered_counts": filtered_function_counts,
            "removed_schema_entries": sum(original_function_counts.values())
            - sum(filtered_function_counts.values()),
        }
        validate_guidance_uses_active_tools(
            generated_pipelines, selected_entries, active_tools
        )

    if args.validate_only:
        handler = handler_class(
            model_name=common_config["model_name"],
            temperature=args.temperature,
            registry_name=guided_model,
            is_fc_model=True,
        )
        preview_entry = deepcopy(selected_entries[0])
        inference_data = (
            guided_preprocess(handler, preview_entry)
            if prompting_completion
            else guided_preprocess(handler, {}, preview_entry)
        )
        if args.guidance_kind == "awm":
            for turn_messages in preview_entry["question"]:
                validate_awm_turn_messages(turn_messages)
        elif args.render_mode == "schema-order-prior":
            inference_data = guided_add_first(
                handler, inference_data, preview_entry["question"][0]
            )
            planned = thread_state.pipelines[0]
            ordered = [tool["name"] for tool in inference_data["function"]]
            if ordered[: len(dict.fromkeys(planned))] != list(
                dict.fromkeys(planned)
            ):
                raise AssertionError("Schema-order guidance validation failed")
        else:
            rendered_messages = json.dumps(preview_entry["question"])
            if "<action_guidance>" not in rendered_messages:
                raise AssertionError("Guidance injection validation failed")
        print(
            json.dumps(
                {
                    "status": "validated",
                    "sample_count": len(selected_entries),
                    "selected_ids": selected_ids,
                    "continual_schema_filter": continual_schema_filter,
                    "function_schema_filter_audit": function_schema_filter_audit,
                },
                sort_keys=True,
            )
        )
        return

    args.result_dir.mkdir(parents=True, exist_ok=True)
    args.score_dir.mkdir(parents=True, exist_ok=True)
    model_identity_sha256 = local_model_identity_sha256(args.model_path)
    bfcl_runtime_sha256 = bfcl_runtime_identity_sha256(
        args.bfcl_root, args.handler_profile
    )
    server_models_sha256 = fetch_server_models_sha256(args.endpoint, args.api_key)
    generation_args = SimpleNamespace(
        temperature=args.temperature,
        result_dir=args.result_dir.resolve(),
        allow_overwrite=False,
        run_ids=False,
        num_threads=args.num_threads,
        num_gpus=1,
        gpu_memory_utilization=0.9,
        backend="vllm",
        skip_server_setup=True,
        local_model_path=str(args.model_path.resolve()),
        lora_modules=None,
        enable_lora=False,
        max_lora_rank=None,
        include_input_log=args.decode_seed is not None,
        exclude_state_log=False,
    )
    baseline_reused_from = None
    if args.decode_seed is not None:
        setattr(handler_class, preprocess_method, seeded_preprocess)
        setattr(handler_class, query_method, seeded_query)
    if args.baseline_only and args.reuse_baseline_run is not None:
        parser.error("--baseline-only cannot reuse an existing baseline")
    if args.reuse_baseline_run is not None:
        baseline_reused_from = reuse_baseline_result(
            args.reuse_baseline_run,
            args.result_dir,
            selected_ids,
            args.evaluation_split,
            args.model_path,
            args.temperature,
            args.server_max_new_tokens,
            args.decode_seed,
            args.num_threads,
            args.disable_thinking,
            no_guidance_model,
            args.handler_profile,
            continual_schema_filter,
            args.allow_inference_errors,
        )
    else:
        generate_results(
            generation_args,
            no_guidance_model,
            deepcopy(selected_entries),
        )
    if args.baseline_only:
        evaluate_results(
            [no_guidance_model],
            ["multi_turn_base"],
            args.result_dir.resolve(),
            args.score_dir.resolve(),
            partial_eval=True,
        )
        summary = summarize_baseline_only(
            args.score_dir,
            args.result_dir,
            selected_ids,
            args.server_max_new_tokens,
            no_guidance_model,
        )
        summary.update(
            {
                "protocol": "official BFCL V4 no-guidance trajectories",
                "scope": f"{args.evaluation_split} conversations selected before outcomes",
                "evaluation_split": args.evaluation_split,
                "sample_seed": args.sample_seed,
                "decode_seed": args.decode_seed,
                "sample_count": args.sample_count,
                "selected_ids": selected_ids,
                "temperature": args.temperature,
                "num_threads": args.num_threads,
                "disable_thinking": args.disable_thinking,
                "server_max_new_tokens": args.server_max_new_tokens,
                "endpoint": args.endpoint,
                "server_models_sha256": server_models_sha256,
                "model_identity_sha256": model_identity_sha256,
                "model_identity_scheme": MODEL_IDENTITY_SCHEME,
                "bfcl_runtime_sha256": bfcl_runtime_sha256,
                "model_path": str(args.model_path.resolve()),
                "handler_profile": args.handler_profile,
                "continual_schema_filter": continual_schema_filter,
                "function_schema_filter_audit": function_schema_filter_audit,
                "selection_source": str(guidance_source),
                "guidance_pipelines_key": args.metrics_pipelines_key,
                "selection_summary": (
                    str(args.selection_summary.resolve())
                    if args.selection_summary is not None
                    else None
                ),
                "gold_modified": False,
            }
        )
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(json.dumps(summary, sort_keys=True))
        if not summary["valid"] and not args.allow_inference_errors:
            raise RuntimeError("BFCL stochastic rollout contains inference errors")
        return
    setattr(handler_class, preprocess_method, guided_preprocess)
    setattr(handler_class, add_first_method, guided_add_first)
    setattr(handler_class, add_next_method, guided_add_next)
    if args.render_mode in {"stepwise-cursor", "gated-cursor"}:
        setattr(handler_class, add_execution_method, guided_add_execution)
    try:
        generate_results(
            generation_args,
            guided_model,
            deepcopy(selected_entries),
        )
    finally:
        setattr(handler_class, preprocess_method, original_preprocess)
        setattr(handler_class, add_first_method, original_add_first)
        setattr(handler_class, add_next_method, original_add_next)
        setattr(handler_class, add_execution_method, original_add_execution)
        setattr(handler_class, query_method, original_query)

    evaluate_results(
        [no_guidance_model, guided_model],
        ["multi_turn_base"],
        args.result_dir.resolve(),
        args.score_dir.resolve(),
        partial_eval=True,
    )
    summary = summarize_scores(
        args.score_dir,
        selected_ids,
        guided_model,
        guided_condition,
        no_guidance_model,
    )
    summary["generation"] = summarize_generation(
        args.result_dir,
        args.server_max_new_tokens,
        guided_model,
        guided_condition,
        no_guidance_model,
    )
    summary.update(
        {
            "protocol": "paired official BFCL V4 partial evaluation",
            "scope": f"{args.evaluation_split} conversations selected before executor outcomes",
            "evaluation_split": args.evaluation_split,
            "sample_seed": args.sample_seed,
            "decode_seed": args.decode_seed,
            "sample_count": args.sample_count,
            "selected_ids": selected_ids,
            "temperature": args.temperature,
            "num_threads": args.num_threads,
            "disable_thinking": args.disable_thinking,
            "server_max_new_tokens": args.server_max_new_tokens,
            "endpoint": args.endpoint,
            "server_models_sha256": server_models_sha256,
            "model_identity_sha256": model_identity_sha256,
            "model_identity_scheme": MODEL_IDENTITY_SCHEME,
            "bfcl_runtime_sha256": bfcl_runtime_sha256,
            "model_path": str(args.model_path.resolve()),
            "handler_profile": args.handler_profile,
            "continual_schema_filter": continual_schema_filter,
            "function_schema_filter_audit": function_schema_filter_audit,
            "guidance_kind": args.guidance_kind,
            "render_mode": args.render_mode,
            "guidance_source": str(guidance_source),
            "guidance_pipelines_key": args.metrics_pipelines_key,
            "awm_memory_sha256": (
                file_sha256(args.awm_memory) if args.awm_memory is not None else None
            ),
            "selection_summary": (
                str(args.selection_summary.resolve())
                if args.selection_summary is not None
                else None
            ),
            "gold_modified": False,
            "baseline_reused_from": (
                str(baseline_reused_from) if baseline_reused_from else None
            ),
        }
    )
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, sort_keys=True))
    if not summary["valid"] and not args.allow_inference_errors:
        raise RuntimeError("BFCL executor run contains inference errors")


def summarize_scores(
    score_dir: Path,
    selected_ids: list[str],
    guided_model: str = ACIL_GUIDANCE_MODEL,
    guided_condition: str = "acil_guidance",
    no_guidance_model: str = NO_GUIDANCE_MODEL,
) -> dict[str, Any]:
    condition_ids = {
        "no_guidance": no_guidance_model.replace("/", "_"),
        guided_condition: guided_model.replace("/", "_"),
    }
    success_sets: dict[str, set[str]] = {}
    condition_metrics: dict[str, dict[str, Any]] = {}
    total_inference_errors = 0
    for condition, registry_dir in condition_ids.items():
        matches = list(
            (score_dir / registry_dir).rglob("BFCL_v4_multi_turn_base_score.json")
        )
        if len(matches) != 1:
            raise FileNotFoundError(
                f"Expected one score file for {condition}, found {len(matches)}"
            )
        rows = _read_jsonl(matches[0])
        header = rows[0]
        failed_ids = {row["id"] for row in rows[1:]}
        inference_error_ids = sorted(
            row["id"]
            for row in rows[1:]
            if row.get("error", {}).get("error_type")
            == "multi_turn:inference_error"
        )
        total_inference_errors += len(inference_error_ids)
        failure_error_types = Counter(
            str(row.get("error", {}).get("error_type") or "unspecified_failure")
            for row in rows[1:]
        )
        successes = set(selected_ids) - failed_ids
        success_sets[condition] = successes
        condition_metrics[condition] = {
            "accuracy": header["accuracy"],
            "correct_count": header["correct_count"],
            "total_count": header["total_count"],
            "accuracy_ci95": list(
                wilson_interval(header["correct_count"], header["total_count"])
            ),
            "successful_ids": sorted(successes),
            "failed_ids": sorted(failed_ids),
            "inference_error_ids": inference_error_ids,
            "failure_error_types": dict(sorted(failure_error_types.items())),
        }

    baseline = success_sets["no_guidance"]
    guided = success_sets[guided_condition]
    guided_only = len(guided - baseline)
    no_guidance_only = len(baseline - guided)
    guided_prefix = guided_condition.removesuffix("_guidance")
    return {
        "valid": total_inference_errors == 0,
        "inference_error_count": total_inference_errors,
        "conditions": condition_metrics,
        "paired": {
            "both_success": len(baseline & guided),
            "both_fail": len(set(selected_ids) - (baseline | guided)),
            f"{guided_prefix}_only_success": guided_only,
            "no_guidance_only_success": no_guidance_only,
            "accuracy_delta": (len(guided) - len(baseline)) / len(selected_ids),
            "discordant_exact_p": exact_mcnemar_p(
                guided_only, no_guidance_only
            ),
        },
    }


def summarize_baseline_only(
    score_dir: Path,
    result_dir: Path,
    selected_ids: list[str],
    server_max_new_tokens: int,
    no_guidance_model: str = NO_GUIDANCE_MODEL,
) -> dict[str, Any]:
    registry_dir = no_guidance_model.replace("/", "_")
    score_matches = list(
        (score_dir / registry_dir).rglob("BFCL_v4_multi_turn_base_score.json")
    )
    if len(score_matches) != 1:
        raise FileNotFoundError(
            f"Expected one no-guidance score file, found {len(score_matches)}"
        )
    rows = _read_jsonl(score_matches[0])
    header = rows[0]
    failed_ids = {row["id"] for row in rows[1:]}
    inference_error_ids = sorted(
        row["id"]
        for row in rows[1:]
        if row.get("error", {}).get("error_type") == "multi_turn:inference_error"
    )
    successes = set(selected_ids) - failed_ids
    failure_error_types = Counter(
        str(row.get("error", {}).get("error_type") or "unspecified_failure")
        for row in rows[1:]
    )
    generation = summarize_generation_condition(
        result_dir, registry_dir, server_max_new_tokens
    )
    return {
        "valid": not inference_error_ids,
        "inference_error_count": len(inference_error_ids),
        "conditions": {
            "no_guidance": {
                "accuracy": header["accuracy"],
                "correct_count": header["correct_count"],
                "total_count": header["total_count"],
                "accuracy_ci95": list(
                    wilson_interval(header["correct_count"], header["total_count"])
                ),
                "successful_ids": sorted(successes),
                "failed_ids": sorted(failed_ids),
                "inference_error_ids": inference_error_ids,
                "failure_error_types": dict(sorted(failure_error_types.items())),
            }
        },
        "generation": {"no_guidance": generation},
    }


def wilson_interval(
    successes: int, trials: int, z: float = 1.959963984540054
) -> tuple[float, float]:
    if trials == 0:
        return (0.0, 0.0)
    rate = successes / trials
    denominator = 1.0 + z * z / trials
    center = (rate + z * z / (2.0 * trials)) / denominator
    margin = (
        z
        * math.sqrt(
            rate * (1.0 - rate) / trials + z * z / (4.0 * trials * trials)
        )
        / denominator
    )
    return center - margin, center + margin


def exact_mcnemar_p(acil_only: int, no_guidance_only: int) -> float:
    discordant = acil_only + no_guidance_only
    if discordant == 0:
        return 1.0
    tail = sum(
        math.comb(discordant, value)
        for value in range(min(acil_only, no_guidance_only) + 1)
    ) / (2**discordant)
    return min(1.0, 2.0 * tail)


def bounded_completion_tokens(
    max_context_length: int,
    input_token_count: int,
    experiment_max_new_tokens: int,
) -> int:
    if experiment_max_new_tokens <= 0:
        raise ValueError("Experiment completion budget must be positive")
    available = max_context_length - input_token_count - 2
    if available <= 0:
        raise ValueError("Formatted executor prompt exceeds the model context")
    return min(experiment_max_new_tokens, available)


def configure_qwen_thinking(prompt: str, *, disable_thinking: bool) -> str:
    if not disable_thinking:
        return prompt
    generation_marker = "<|im_start|>assistant\n"
    if not prompt.endswith(generation_marker):
        raise ValueError("Qwen prompt lacks the terminal assistant generation marker")
    return prompt + "<think>\n\n</think>\n\n"


def normalize_qwen_history_for_prompt(
    messages: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """Make malformed model calls serializable without changing scored output."""
    normalized = deepcopy(messages)
    repairs = 0
    for message in normalized:
        if message.get("role") != "assistant":
            continue
        serializable_calls = []
        for tool_call in message.get("tool_calls", []):
            if not isinstance(tool_call, dict):
                repairs += 1
                continue
            function = tool_call.get("function", tool_call)
            if not isinstance(function, dict) or "name" not in function:
                repairs += 1
                continue
            if "arguments" not in function:
                function["arguments"] = {}
                repairs += 1
            serializable_calls.append(tool_call)
        if "tool_calls" in message:
            message["tool_calls"] = serializable_calls
    return normalized, repairs


def summarize_generation(
    result_dir: Path,
    server_max_new_tokens: int,
    guided_model: str = ACIL_GUIDANCE_MODEL,
    guided_condition: str = "acil_guidance",
    no_guidance_model: str = NO_GUIDANCE_MODEL,
) -> dict[str, dict[str, Any]]:
    conditions = {
        "no_guidance": no_guidance_model.replace("/", "_"),
        guided_condition: guided_model.replace("/", "_"),
    }
    summary: dict[str, dict[str, Any]] = {}
    for condition, registry_dir in conditions.items():
        summary[condition] = summarize_generation_condition(
            result_dir, registry_dir, server_max_new_tokens
        )
    return summary


def summarize_generation_condition(
    result_dir: Path, registry_dir: str, server_max_new_tokens: int
) -> dict[str, Any]:
    matches = list(
        (result_dir / registry_dir).rglob("BFCL_v4_multi_turn_base_result.json")
    )
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected one result file for {registry_dir}, found {len(matches)}"
        )
    rows = _read_jsonl(matches[0])
    input_tokens = [
        int(value)
        for row in rows
        for value in flatten_numbers(row.get("input_token_count", []))
    ]
    output_tokens = [
        int(value)
        for row in rows
        for value in flatten_numbers(row.get("output_token_count", []))
    ]
    latencies = [
        float(value)
        for row in rows
        for value in flatten_numbers(row.get("latency", []))
    ]
    return {
        "requests": len(output_tokens),
        "mean_input_tokens": _mean(input_tokens),
        "max_input_tokens": max(input_tokens, default=0),
        "mean_output_tokens": _mean(output_tokens),
        "max_output_tokens": max(output_tokens, default=0),
        "server_cap_hits": sum(
            value >= server_max_new_tokens for value in output_tokens
        ),
        "mean_latency_seconds": _mean(latencies),
        "p95_latency_seconds": percentile(latencies, 0.95),
        "request_latencies_seconds": latencies,
        "conversation_wall_latency_seconds": sum(latencies),
        "request_trace_by_id": {
            str(row["id"]): extract_seeded_request_trace(row) for row in rows
        },
        "history_tool_call_repairs": sum(
            int(request.get("history_tool_call_repairs", 0))
            for row in rows
            for request in extract_seeded_request_trace(row)
        ),
        "initial_state_sha256_by_id": {
            str(row["id"]): extract_initial_state_sha256(row) for row in rows
        },
    }


def extract_seeded_request_trace(value: Any) -> list[dict[str, Any]]:
    trace: list[dict[str, Any]] = []

    def visit(item: Any) -> None:
        if isinstance(item, Mapping):
            if item.get("role") == "inference_input" and isinstance(
                item.get("content"), Mapping
            ):
                content = item["content"]
                if "prompt_sha256" in content and "decode_seed" in content:
                    request = {
                        "request_index": int(content["request_index"]),
                        "turn_index": int(content.get("turn_index", -1)),
                        "decode_seed": int(content["decode_seed"]),
                        "prompt_sha256": str(content["prompt_sha256"]),
                    }
                    if "history_tool_call_repairs" in content:
                        request["history_tool_call_repairs"] = int(
                            content["history_tool_call_repairs"]
                        )
                    trace.append(request)
            for nested in item.values():
                visit(nested)
        elif isinstance(item, list):
            for nested in item:
                visit(nested)

    visit(value.get("inference_log", value) if isinstance(value, Mapping) else value)
    return sorted(trace, key=lambda row: row["request_index"])


def extract_initial_state_sha256(value: Mapping[str, Any]) -> str | None:
    inference_log = value.get("inference_log", [])
    if not isinstance(inference_log, list):
        return None
    for entry in inference_log:
        if not isinstance(entry, list):
            continue
        states = [
            item
            for item in entry
            if isinstance(item, Mapping) and item.get("role") == "state_info"
        ]
        if states:
            encoded = json.dumps(
                states, ensure_ascii=True, separators=(",", ":"), sort_keys=True
            ).encode("utf-8")
            return hashlib.sha256(encoded).hexdigest()
    return None


def flatten_numbers(value: Any) -> list[float]:
    if isinstance(value, (int, float)):
        return [float(value)]
    if isinstance(value, list):
        return [number for item in value for number in flatten_numbers(item)]
    return []


def _mean(values: list[int] | list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def percentile(values: list[float], quantile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, math.ceil(quantile * len(ordered)) - 1)
    return float(ordered[index])


def stable_decode_seed(base_seed: int, conversation_id: str, request_index: int) -> int:
    digest = hashlib.sha256(
        f"{base_seed}:{conversation_id}:{request_index}".encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def local_model_identity_sha256(model_path: Path) -> str:
    files = [
        model_path / name
        for name in (
            "config.json",
            "generation_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
        )
        if (model_path / name).is_file()
    ]
    if not files:
        raise FileNotFoundError(f"No model identity files found in {model_path}")
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    for path in sorted(model_path.glob("*.safetensors")):
        stat = path.stat()
        digest.update(path.name.encode("utf-8"))
        digest.update(f":{stat.st_size}".encode("utf-8"))
        digest.update(b"\0")
        with path.open("rb") as handle:
            digest.update(handle.read(MODEL_IDENTITY_EDGE_BYTES))
            if stat.st_size > MODEL_IDENTITY_EDGE_BYTES:
                handle.seek(max(0, stat.st_size - MODEL_IDENTITY_EDGE_BYTES))
                digest.update(handle.read(MODEL_IDENTITY_EDGE_BYTES))
        digest.update(b"\0")
    return digest.hexdigest()


def fetch_server_models_sha256(endpoint: str, api_key: str) -> str:
    request = Request(endpoint.rstrip("/") + "/models")
    if api_key:
        request.add_header("Authorization", f"Bearer {api_key}")
    with urlopen(request, timeout=30) as response:
        payload = json.loads(response.read().decode("utf-8"))
    encoded = json.dumps(
        payload, ensure_ascii=True, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def bfcl_runtime_identity_sha256(
    root: Path, handler_profile: str = HANDLER_PROFILE_QWEN
) -> str:
    handler_file = {
        HANDLER_PROFILE_QWEN: "qwen_fc.py",
        HANDLER_PROFILE_PHI4_MINI: "openai_completion.py",
        HANDLER_PROFILE_GRANITE4: "granite_4.py",
        HANDLER_PROFILE_LLAMA3: "llama.py",
    }.get(handler_profile)
    if handler_file is None:
        raise ValueError(f"Unsupported handler profile: {handler_profile}")
    relative_paths = (
        "bfcl_eval/_llm_response_generation.py",
        "bfcl_eval/eval_checker/eval_runner.py",
        "bfcl_eval/model_handler/base_handler.py",
        "bfcl_eval/model_handler/local_inference/base_oss_handler.py",
        (
            "bfcl_eval/model_handler/api_inference/openai_completion.py"
            if handler_profile == HANDLER_PROFILE_PHI4_MINI
            else f"bfcl_eval/model_handler/local_inference/{handler_file}"
        ),
    )
    digest = hashlib.sha256()
    for relative in relative_paths:
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(f"Missing BFCL runtime file: {path}")
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_generated_pipelines(
    path: Path, split: str, *, key: str = "generated_pipelines"
) -> dict[str, list[str]]:
    generated: Any = _read_json(path)
    for component in key.split("."):
        if not component or not isinstance(generated, Mapping) or component not in generated:
            raise ValueError(f"Pipeline key {key!r} does not exist in {path}")
        generated = generated[component]
    if isinstance(generated, Mapping) and split in generated and isinstance(generated[split], dict):
        generated = generated[split]
    if not isinstance(generated, dict) or not all(
        isinstance(pipeline, list) for pipeline in generated.values()
    ):
        raise ValueError(
            f"{key} in {path} does not contain a flat {split} mapping"
        )
    return generated


def load_external_continual_pipelines(
    path: Path, *, method: str, phase: int
) -> dict[str, list[str]]:
    rows = _read_jsonl(path)
    selected = [
        row
        for row in rows
        if str(row.get("method")) == method
        and int(row.get("phase", -1)) == phase
        and str(row.get("evaluation_point", "post_update")) == "post_update"
    ]
    if not selected:
        raise ValueError(f"No external predictions for method={method} phase={phase}")
    pipelines: dict[str, list[str]] = {}
    for row in selected:
        sample_id = str(row["sample_id"])
        if sample_id in pipelines:
            raise ValueError(f"Duplicate external pipeline for {sample_id}")
        pipeline = row.get("pipeline", [])
        if not isinstance(pipeline, list):
            raise TypeError(f"External pipeline for {sample_id} must be a list")
        pipelines[sample_id] = list(map(str, pipeline))
    return pipelines


def load_external_continual_guidance(
    path: Path, *, method: str, phase: int
) -> dict[str, str]:
    rows = _read_jsonl(path)
    selected = [
        row
        for row in rows
        if str(row.get("method")) == method
        and int(row.get("phase", -1)) == phase
        and str(row.get("evaluation_point", "post_update")) == "post_update"
    ]
    if not selected:
        raise ValueError(f"No external guidance for method={method} phase={phase}")
    guidance: dict[str, str] = {}
    for row in selected:
        sample_id = str(row["sample_id"])
        if sample_id in guidance:
            raise ValueError(f"Duplicate external guidance for {sample_id}")
        value = str(row.get("guidance", "")).strip()
        if not value:
            raise ValueError(f"External guidance for {sample_id} is empty")
        guidance[sample_id] = value
    return guidance


def load_selected_conversation_ids(
    path: Path, generated_pipelines: Mapping[str, Sequence[str]]
) -> list[str]:
    selected_ids = selection_ids_from_summary(path)
    available = {
        sample_id.split(":turn-", 1)[0] for sample_id in generated_pipelines
    }
    missing = set(selected_ids) - available
    if missing:
        raise ValueError(f"Selected conversations lack pipelines: {sorted(missing)}")
    return sorted(selected_ids)


def selection_ids_from_summary(path: Path) -> list[str]:
    payload = _read_json(path)
    selected_ids = [str(value) for value in payload.get("selected_ids", [])]
    if not selected_ids or len(selected_ids) != len(set(selected_ids)):
        raise ValueError("selection summary must contain unique selected_ids")
    return sorted(selected_ids)


def load_continual_schema_filter(
    manifest_path: Path,
    phase_index: int,
    evaluation_split: str,
    selected_ids: Sequence[str],
) -> tuple[set[str], dict[str, Any]]:
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    phases = manifest.get("phases", [])
    if not 0 <= phase_index < len(phases):
        raise ValueError(f"Continual phase {phase_index} is outside the manifest")
    phase = phases[phase_index]
    if int(phase.get("phase", -1)) != phase_index:
        raise ValueError("Continual manifest phases are not indexed contiguously")
    if "pool" in phase:
        allowed_ids = set(phase["pool"]["all_seen"]["conversation_ids"])
    else:
        try:
            allowed_ids = set(
                phase["splits"][evaluation_split]["all_seen"]["conversation_ids"]
            )
        except KeyError as error:
            raise ValueError(
                f"Manifest has no {evaluation_split} all_seen bucket"
            ) from error
    outside = set(selected_ids) - allowed_ids
    if outside:
        raise ValueError(
            f"Selected conversations are not released in phase {phase_index}: "
            f"{sorted(outside)}"
        )
    active_tools = set(map(str, phase.get("active_tools", [])))
    if not active_tools:
        raise ValueError("Continual phase has no active tools")
    active_tools_sha256 = hashlib.sha256(
        json.dumps(sorted(active_tools), separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    contract = {
        "manifest": str(manifest_path.resolve()),
        "manifest_file_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "manifest_sha256": manifest.get("manifest_sha256"),
        "phase": phase_index,
        "active_tool_count": len(active_tools),
        "active_tools_sha256": active_tools_sha256,
        "filter_rule": "official function schemas intersected with phase active_tools",
    }
    return active_tools, contract


def filter_entry_functions(
    entry: dict[str, Any], active_tools: set[str]
) -> dict[str, Any]:
    filtered = deepcopy(entry)
    functions = filtered.get("function")
    if not isinstance(functions, list):
        raise ValueError(f"BFCL entry {entry.get('id')} has no function list")
    filtered["function"] = [
        function
        for function in functions
        if isinstance(function, dict) and str(function.get("name")) in active_tools
    ]
    if not filtered["function"]:
        raise ValueError(
            f"BFCL entry {entry.get('id')} has no active function schemas"
        )
    return filtered


def validate_guidance_uses_active_tools(
    generated_pipelines: Mapping[str, Sequence[str]],
    entries: Sequence[dict[str, Any]],
    active_tools: set[str],
) -> None:
    for entry in entries:
        conversation_id = str(entry["id"])
        for turn_index in range(len(entry["question"])):
            sample_id = f"{conversation_id}:turn-{turn_index}"
            pipeline = generated_pipelines.get(sample_id)
            if pipeline is None:
                continue
            future = set(map(str, pipeline)) - active_tools
            if future:
                raise ValueError(
                    f"Guidance for {sample_id} uses future tools: {sorted(future)}"
                )


def reuse_baseline_result(
    source_run: Path,
    result_dir: Path,
    selected_ids: list[str],
    evaluation_split: str,
    model_path: Path,
    temperature: float,
    server_max_new_tokens: int,
    decode_seed: int | None = None,
    num_threads: int = 1,
    disable_thinking: bool = False,
    no_guidance_model: str = NO_GUIDANCE_MODEL,
    handler_profile: str = HANDLER_PROFILE_QWEN,
    continual_schema_filter: dict[str, Any] | None = None,
    allow_inference_errors: bool = False,
) -> Path:
    source_run = source_run.resolve()
    source_summary = _read_json(source_run / "summary.json")
    actual_split = _evaluation_split_from_summary(source_summary)
    expected = {
        "temperature": temperature,
        "server_max_new_tokens": server_max_new_tokens,
        "decode_seed": decode_seed,
        "num_threads": num_threads,
        "disable_thinking": disable_thinking,
        "handler_profile": handler_profile,
    }
    mismatches = {
        key: {"expected": value, "actual": source_summary.get(key)}
        for key, value in expected.items()
        if source_summary.get(
            key,
            (
                1
                if key == "num_threads"
                else False
                if key == "disable_thinking"
                else HANDLER_PROFILE_QWEN
                if key == "handler_profile"
                else None
            ),
        )
        != value
    }
    source_model_identity = source_summary.get("model_identity_sha256")
    if source_model_identity is not None:
        expected_model_identity = local_model_identity_sha256(model_path)
        source_identity_scheme = source_summary.get("model_identity_scheme")
        if source_identity_scheme not in (None, MODEL_IDENTITY_SCHEME):
            mismatches["model_identity_scheme"] = {
                "expected": MODEL_IDENTITY_SCHEME,
                "actual": source_identity_scheme,
            }
        if source_model_identity != expected_model_identity:
            mismatches["model_identity_sha256"] = {
                "expected": expected_model_identity,
                "actual": source_model_identity,
            }
    elif source_summary.get("model_path") != str(model_path.resolve()):
        mismatches["model_path"] = {
            "expected": str(model_path.resolve()),
            "actual": source_summary.get("model_path"),
        }
    source_schema_filter = source_summary.get("continual_schema_filter")
    if _continual_schema_signature(source_schema_filter) != _continual_schema_signature(
        continual_schema_filter
    ):
        mismatches["continual_schema_filter"] = {
            "expected": continual_schema_filter,
            "actual": source_schema_filter,
        }
    if actual_split != evaluation_split:
        mismatches["evaluation_split"] = {
            "expected": evaluation_split,
            "actual": actual_split,
        }
    source_selected_ids = {
        str(value) for value in source_summary.get("selected_ids", [])
    }
    requested_ids = set(selected_ids)
    if not requested_ids <= source_selected_ids:
        mismatches["selected_ids"] = {
            "expected_subset": sorted(requested_ids),
            "actual": sorted(source_selected_ids),
        }
    baseline = source_summary.get("conditions", {}).get("no_guidance", {})
    relevant_inference_errors = sorted(
        requested_ids
        & {str(value) for value in baseline.get("inference_error_ids", [])}
    )
    if relevant_inference_errors and not allow_inference_errors:
        mismatches["baseline_inference_error_ids"] = {
            "expected": [],
            "actual": relevant_inference_errors,
        }
    if mismatches:
        raise ValueError(f"Baseline reuse protocol mismatch: {mismatches}")

    registry_dir = no_guidance_model.replace("/", "_")
    matches = [
        path
        for path in source_run.rglob("BFCL_v4_multi_turn_base_result.json")
        if registry_dir in path.parts
    ]
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected one reusable baseline result, found {len(matches)}"
        )
    source_result = matches[0]
    result_rows = _read_jsonl(source_result)
    result_ids = [row["id"] for row in result_rows]
    if len(result_ids) != len(set(result_ids)) or set(result_ids) != source_selected_ids:
        raise ValueError("Reusable baseline result IDs do not match its summary")
    selected_rows = [row for row in result_rows if row["id"] in requested_ids]
    if {row["id"] for row in selected_rows} != requested_ids:
        raise ValueError("Reusable baseline result does not cover selected IDs")

    target = (
        result_dir.resolve()
        / registry_dir
        / "multi_turn"
        / "BFCL_v4_multi_turn_base_result.json"
    )
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite existing baseline result: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    if requested_ids == source_selected_ids:
        shutil.copy2(source_result, target)
    else:
        target.write_text(
            "".join(json.dumps(row) + "\n" for row in selected_rows),
            encoding="utf-8",
        )
    return source_run


def _continual_schema_signature(value: Any) -> Any:
    if value is None:
        return None
    if not isinstance(value, dict):
        return value
    return {
        key: value.get(key)
        for key in (
            "manifest_file_sha256",
            "manifest_sha256",
            "phase",
            "active_tool_count",
            "active_tools_sha256",
            "filter_rule",
        )
    }


def _evaluation_split_from_summary(summary: dict[str, Any]) -> str:
    explicit = summary.get("evaluation_split")
    if explicit in {"train", "validation", "heldout"}:
        return str(explicit)
    scope = str(summary.get("scope", "")).lower()
    if "train" in scope:
        return "train"
    if "validation" in scope:
        return "validation"
    if "held-out" in scope or "heldout" in scope:
        return "heldout"
    raise ValueError("Baseline summary does not identify its evaluation split")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


if __name__ == "__main__":
    main()
