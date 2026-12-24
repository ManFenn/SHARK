# Minimal package scope

The source package includes data loaders and native benchmark evaluators for
ToolSandbox, ToolHop, and BFCL-stream.
Only ToolSandbox's original dependency-aware teacher prompt is bundled,
along with its executor feedback and Positive-hard fitting.

ToolHop teacher sampling requires an external prompt file. Other methods,
the separate candidate-scoring prompt, and their execution modes are omitted.
SHARK evaluation still reads existing roadmap artifacts and runs the same
executor without guidance as a control. No weights, datasets, plan artifacts, experiment
outputs, or server scripts are included. Original optional resume flags are
not enabled by the supplied recipe.

The data Release and archive are named `BFCL-stream` and `BFCL-stream.zip`.
No release version suffix is used. The
original refined head experiment fits its merged Startup once, then uses 0.9
discount on nonempty updates. Empty releases leave both matrices unchanged.
The same raw records, splits, and tool inventory are used across schedules.

Run `python -m pytest` locally after installing the development dependencies.
Two tests require PyTorch and are skipped in the lightweight environment.
One original renderer test is an expected failure because the guarded renderer
says `soft prior` rather than the literal phrase `non-binding`.

New model scores must come from complete model runs. Unit tests and byte-level
source identity do not establish benchmark accuracy. Paper values and archived
results are not edited by this release.
