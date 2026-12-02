# Original experiment entry points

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
`train_toolsandbox_positive_hard_acil`, and `run_toolsandbox_pilot`. The original
teacher sampler uses dependency-aware prompting, sequential diversity context,
and earlier feedback across rounds. It is not replaced by three repetitions
of a newly written generic prompt. The original execution and answer/argument
handling are retained.

```bash
shark-assets qwen3-32b --download --root "$SHARK_ASSETS"

shark run train_toolsandbox_positive_hard_acil \
  --evaluations /path/to/round-01/teacher-evaluations.jsonl \
  --evaluations /path/to/round-02/teacher-evaluations.jsonl \
  --evaluations /path/to/round-03/teacher-evaluations.jsonl \
  --guidance-data /path/to/toolsandbox-oracle-local.jsonl \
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
all 990 protocol tasks from the official 995-task file. Candidate collection,
feedback, and outcome fitting use `sample_toolhop_teacher_pipelines`,
`run_toolhop_pair`, `build_toolhop_transductive_outcomes`, and
`train_toolsandbox_outcome_acil` with `--task-id-mode exact --reward-field reward`.
The archived ToolHop teacher is
[Qwen3-30B-A3B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507).
The final execution
recipe uses `run_toolhop_pair`, maximum nine turns, 1,024 generation tokens,
temperature 0.1, and seed 0. Run the complete population with `--limit 0`.
Teacher data is benchmark-specific and is not borrowed from ToolSandbox.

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
