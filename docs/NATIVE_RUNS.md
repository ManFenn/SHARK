# Minimal package experiment entry points

For model runs, install the extras below in the Python 3.11 environment from
the [quick start](../README.md#quick-start). See [asset setup](ASSETS.md)
for upstream runtime dependencies. The benchmark runners use an
OpenAI-compatible executor endpoint.

```bash
python -m pip install -e '.[download,models,execution,toolhop,toolsandbox,bfcl]'
```

`shark run` passes arguments to the original experiment script. Use
`shark run SCRIPT --help` to see its arguments.

## ToolSandbox

The original order is dataset export, three teacher proposal/target-executor
feedback rounds, outcome-based head fitting, roadmap generation, and native
execution. The paper's Qwen3-4B configuration uses Positive-hard selection,
routing features, ridge 0.001, semantic prior scale 0.1, and maximum eight
actions. The original Positive-hard entry point calls the raw-weighted fitter
after selecting one best positive plan per supported task. Its final
executor uses Adaptive guidance, temperature 0.1, auto user mode, environment
seed 0, and the selected decode seed. The one example decode seed is 0.

Use `sample_teacher_pipelines`, `evaluate_teacher_pipelines`,
`train_toolsandbox_positive_hard_acil`, and `run_toolsandbox_pilot`. This is
the only benchmark with a bundled teacher prompt. The recipe uses the
original dependency-aware prompt, with sequential diversity context and earlier
executor feedback available. The original execution and answer/argument handling
are retained.

```bash
shark-assets qwen3-32b --download --root "$SHARK_ASSETS"

shark run build_toolsandbox_full_manifest \
  --guidance-data /path/to/toolsandbox-paper91.jsonl \
  --output outputs/toolsandbox-manifest.json

shark run sample_teacher_pipelines \
  --guidance-data /path/to/toolsandbox-paper91.jsonl \
  --task-ids-from-metrics outputs/toolsandbox-manifest.json --task-split training \
  --model Qwen/Qwen3-32B --base-url http://127.0.0.1:8030/v1 \
  --samples-per-task 1 --round-index 1 --sample-index-offset 0 \
  --dependency-aware --diversity-mode sequential \
  --output outputs/round-01/teacher-candidates.jsonl

shark run evaluate_teacher_pipelines \
  --candidates outputs/round-01/teacher-candidates.jsonl \
  --model Qwen/Qwen3-4B --base-url http://127.0.0.1:8010/v1 \
  --output outputs/round-01/teacher-evaluations.jsonl
```

Use the names served by your endpoints. To export the optional schema file, run
the following in the ToolSandbox export environment, then pass the file to the
sampler with `--tool-contracts`.

```bash
python -c 'import json; from shark.data.toolsandbox import load_toolsandbox_tool_contracts; print(json.dumps(load_toolsandbox_tool_contracts()))' > toolsandbox-contracts.json
```

For rounds 2 and 3, increment the round and sample indices and change the output
paths. Pass each earlier round's evaluation JSONL via a separate
`--prior-evaluations` argument to both scripts, so the sampler can see outcomes
and the evaluator can skip repeats.

```bash
shark run train_toolsandbox_positive_hard_acil \
  --evaluations /path/to/round-01/teacher-evaluations.jsonl \
  --evaluations /path/to/round-02/teacher-evaluations.jsonl \
  --evaluations /path/to/round-03/teacher-evaluations.jsonl \
  --guidance-data /path/to/toolsandbox-paper91.jsonl \
  --model "$SHARK_ASSETS/qwen3-4b" --device cuda:0 \
  --output-dir outputs/toolsandbox-head --ridge 0.001 \
  --semantic-prior-scale 0.1 --generation-batch-size 1
```

No infrastructure-specific launchers are distributed. Original script outputs
are the original experiment artifacts. No additional checkpoint files or
monitoring services are introduced. Do not pass optional resume flags when
running the provided single-seed recipe.

## ToolHop

Use `audit_toolhop_dataset` and `build_toolhop_transductive_subset` to retain
all 990 protocol tasks from the official 995-task file. Native evaluation uses
`run_toolhop_pair`: select `--condition baseline` without a plan file, or
`--condition acil --guidance /path/to/toolhop-plans.json` with existing plans.
The paper execution settings are nine turns, 1,024 generation tokens,
temperature 0.1, and seed 0. Run the complete population with `--limit 0`.
ToolHop teacher generation is available with your own prompt file:

```bash
shark run sample_toolhop_teacher_pipelines \
  --guidance-data /path/to/toolhop-subset.jsonl \
  --model YOUR_TEACHER_MODEL --base-url http://127.0.0.1:8040/v1 \
  --prompt-file /path/to/your-chat-messages.json --round-index 1 \
  --output outputs/toolhop-candidates.json
```

Use the subset JSONL from `build_toolhop_transductive_subset`. The prompt file
is a JSON array of chat messages with `role` and string `content`. Across
the messages include the literal placeholders `{{task}}` and
`{{available_tools}}`. Optional retry placeholders are
`{{previous_response}}` and `{{parser_error}}`. The sampler expects the
teacher to return a JSON object with a nonempty `pipeline` array of available
tool names. No prompt template is shipped, and no fallback text is injected.
The candidate JSON uses `generated_pipelines` and can be passed to
`run_toolhop_pair --condition acil --guidance`.

## BFCL

The original stages are `build_bfcl_continual_feature_cache`, validation with
`evaluate_bfcl_continual`, free-running planning with
`evaluate_bfcl_continual_free_running`, conversation selection with
`build_bfcl_continual_executor_selections`, and official execution with
`run_bfcl_executor_pair`. The latter needs a complete upstream BFCL checkout.
Use the released v4 raw
data rather than substituting another source version.

The head study uses raw features, fixed released prefix targets, ridge 0.001,
zero prior, maximum 12 actions, and 0.9 discount on each nonempty continuation.
The original scripts choose parameters on validation data. The released default
corresponds to the archived selected values. Their validation/heldout boundaries
and metric functions are unchanged.

For update-frequency comparisons, use the released coarse/k5/k1 equivalent
manifests and the same Startup state. The original scripts provide locked and
shared Startup arguments. The refined locked Startup has 514 prefix rows.
Main executor evaluation uses the original `full-plan-prior` BFCL renderer and
temperature 0.0. It is not replaced by ToolSandbox's Adaptive prompt.

## Verification

The BFCL release builder checks raw-record equivalence, complete
coverage, disjoint conversations, release eligibility, no repeated training
turns, and all three historical schedules. The distribution uses one model
seed 0 and one fixed data-stream configuration, not a three-seed queue.
