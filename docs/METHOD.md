# Original method implementation

The original files, not a second implementation, are the authority.

| Component | Packaged original file |
|---|---|
| Action vocabulary and stable tokens | `cag/model/action_tokens.py` |
| Frozen feature extraction and generation | `cag/model/qwen_action_features.py` |
| Prior-centered ridge and batch RLS | `cag/model/analytic_action_head.py` |
| Multi-solution prefix targets | `cag/model/prefix_targets.py` |
| Teacher prompt and roadmap renderer | `cag/planning/teacher_sampling.py` |
| Static outcome-based fitting | `experiments/train_toolsandbox_outcome_acil.py` |
| Positive-hard selection | `experiments/prepare_toolsandbox_p0_ablation_inputs.py` |
| ToolSandbox execution | `cag/execution/toolsandbox_runner.py` |
| BFCL guidance | `cag/execution/bfcl_guidance.py` |
| BFCL free-running head evaluation | `experiments/evaluate_bfcl_continual_free_running.py` |

Routing features use the original task-only routing system prompt. Raw BFCL
features use the original task chat template without that system prompt.
Action embeddings initialize from names with underscores replaced by spaces.
The start/end descriptions remain `action plan` and `end pipeline`. The final
hidden vector is normalized and receives one bias coordinate. The semantic
output prior, action masks, prefix ordering, and floating-point routines are
unchanged.

The archived static results and BFCL head diagnostic have distinct supervision
paths. Static heads consume target-executor outcomes. The BFCL head experiment
consumes fixed released reference-prefix targets. The package does not rewrite
the latter as a fresh teacher-sampling experiment. Native BFCL conversation exact
and free-running turn-level plan exact remain different metrics.

The previously reconstructed `shark.head`, `shark.features`, native training
runners, and JSON-sequence demo have been removed.
