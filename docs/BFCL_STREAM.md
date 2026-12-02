# BFCL-stream specification

This is a derived continual-learning benchmark protocol over BFCL v4 multi-turn
base. Its contribution is a deterministic release stream and heldout evaluation
design, not a claim that the underlying tasks or tools were newly authored.

The paper uses a fixed 140/30/30 conversation split, containing 513/110/111 turns.
The release copies these exact files instead of regenerating them from a seed.
The release contains one reference configuration with schedule seed 20260719,
plus all three paper update-frequency settings. It contains no multi-seed sweep.
Tool order is selected only from training conversations. Each whole conversation
is delayed until the union of tools in all its canonical calls is active. This
uses evaluation references only to establish eligibility, not to learn the schedule.

| Checkpoint | Tools | Train conv. | Heldout conv. | Heldout turns |
|---|---|---|---|---|
| Startup | 52 | 59 | 14 | 58 |
| Inc. 1 | 77 | 84 | 16 | 66 |
| Inc. 2 | 103 | 115 | 23 | 90 |
| Inc. 3 | 128 | 140 | 30 | 111 |

## Update-frequency settings

All three settings start from the same Startup state, after base
phases 0 and 1. Startup has 52 active tools and 230 training turns. The remaining
76 tools and 283 training turns are identical across the settings.

| CLI option | Post-Startup releases | Tools per release | Stored manifest |
|---|---|---|---|
| `--updates 3` | 3 | 25, 26, 25 | `streams/updates-3.json` |
| `--updates 16` | 16 | At most 5 | `streams/updates-16.json` |
| `--updates 76` | 76 | 1 | `streams/updates-76.json` |

The archived refinement algorithm preserves the three macro boundaries. Within
each macro group it orders tools using only newly eligible training conversations,
fractional coverage of pending training requirements, and deterministic
tie-breaking, then chunks that order. It does not randomly repartition turns or
change the split. All three manifests match the archived coarse/k5/k1 schedules.

Use `load_bfcl_stream(path, updates=16)`. Phase 0 describes the shared Startup
population, not a request to retrain it. `update_steps()` returns only continuation
phases 1 through 16. The raw five-phase initialization stream is available by
omitting `updates`. `tasks('train', phase)` returns only new training turns, while
validation and heldout default to cumulative released data.

The stream records the actual original implementation policy. The refined head
experiment fits the merged Startup once over 514 reference-prefix rows, with a
zero prior and ridge 0.001. Each nonempty continuation uses discount 0.9. Empty
releases leave both matrices unchanged. There is no per-granularity discount
rescaling. The earlier added metadata describing `0.9 ** (3 / m)` was incorrect
and is superseded. No optimizer or model inference runs in the data loader.

Some tool releases unlock no new training conversations. The reference setting
has 0, 8, and 46 such releases for 3, 16, and 76 releases, respectively. Keep these
explicit rather than filling them with old tasks. Release count does not mean
the same count of nonempty training batches. Heldout eligibility remains atomic
at the conversation level, including at these tool-only releases.

## Checkpoint semantics

The original main stream keeps raw phases 0 through 4. Report raw phase 1 as
Startup and phases 2/3/4 as increments. The refined head diagnostic instead has
one merged Startup phase, fitted once and then reused across 3/16/76 settings.
Do not substitute sequential raw-phase fitting for that locked refined Startup.
`paper_checkpoints()` exposes the four macro
labels for both the raw stream and each refined setting. Its `phase` field is
the appropriate index in the selected stream, not necessarily a raw phase index.

The loader returns only new training turns by default. Validation and heldout
returns are cumulative. Each raw training turn is released once. Later data may
contain previously introduced tools, which can improve older-tool competence
without replaying old raw tasks. Training reference-prefix labels are used by
the original head diagnostic. Heldout references are used only for scoring and
release eligibility. Use `planner_input()` to keep labels out of model prompts.

## Evaluation

Main-table scores are conversation-level executor exact accuracy. A conversation
is successful only if the upstream execution evaluator's full task criterion is
satisfied. Plan exact is a different, turn-level diagnostic and cannot substitute
for that metric. Average checkpoint score uses the four reported checkpoints.
AULC integrates their scores against active-tool counts [52, 77, 103, 128] and
normalizes by 128 - 52. The update-frequency diagnostic instead integrates all
selected stream checkpoints against their active-tool counts, from Startup
through the final release. Do not substitute just four macro checkpoints for
the 16/76-release AULC. Do not include the pre-Startup raw phase 0 in averages.
Retention/forgetting require cohort-by-checkpoint scores, not differences between
cumulative scores that have different denominators.

## Audited properties

The release builder checks exact archived split hashes, complete raw-v4 coverage,
record-level source equivalence, disjoint conversations, train-only schedule
reconstruction, add-only activation, required-tool availability, no repeated new
training samples, shared Startup and final populations, exact historical equality
for all three update granularities, and all counts above.

This controlled stream is suitable for additive tool availability and retention
experiments. It is not a test of unseen tool semantics or arbitrary schema drift.
The upstream snapshot's Git commit was not retained, so provenance uses exact
bundled original records. Users can construct custom schedules with
`shark.data.stream_builder` and `shark.data.refined_stream`. Custom schedules
are separate from this fixed reference release.
