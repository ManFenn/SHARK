# Release scope

The distribution uses the actual experiment source. The original source/test
files are copied without rewriting. No algorithm, feature prompt, target, renderer,
hyperparameter, or scoring implementation is rewritten.

The only new code concerns packaging, HF asset downloads, data-bundle loading
and loading, and dispatching original scripts. The package
does not include weights, datasets, experiment outputs, server scripts, or a
new automatic checkpoint/resume layer. Original optional resume flags are not
enabled by the supplied recipe.

The data Release and archive are named `BFCL-stream` and `BFCL-stream.zip`.
No release version suffix is used. The
original refined head experiment fits its merged Startup once, then uses 0.9
discount on nonempty updates. Empty releases leave both matrices unchanged.
The earlier per-release rescaling description did not match the experiment
code and must not be used for reproduction. Every raw record, split, tool
schedule, and release population is unchanged.

Local checks currently pass 96 tests. Five original tests require PyTorch and
are skipped in the lightweight environment. One original renderer test is a
known expected failure because it requires the literal phrase `non-binding`
in a guarded renderer that says `soft prior`. The original source and test are
both preserved, rather than changing the prompt to satisfy that string check.
GPU validation runs the model-dependent code separately.

New model scores must come from complete model runs. Unit tests and byte-level
source identity do not establish benchmark accuracy. Paper values and archived
results are not edited by this release.
