# Asset sources and environments

Models and ToolHop use the official Hugging Face repositories in
`shark/assets.json`. Revision pins identify the checked download snapshot, not
a claim that every historical experiment stored the same Hub revision. Downloads
use the [Hub snapshot API](https://huggingface.co/docs/huggingface_hub/guides/download).
Interrupted downloads reuse the local metadata cache on the next invocation.

- [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) and [Qwen3-32B](https://huggingface.co/Qwen/Qwen3-32B)
- [ToolHop](https://huggingface.co/datasets/bytedance-research/ToolHop)
- [ToolSandbox](https://github.com/apple/ToolSandbox)
- [BFCL](https://github.com/ShishirPatil/gorilla/tree/main/berkeley-function-call-leaderboard)

The official BFCL Hub snapshot inspected during packaging uses v3 filenames.
The SHARK paper stream uses the bundled v4 source files. Do not silently rename
v3 files or substitute a newer random split. The BFCL-stream release supplies v4 data.

## ToolSandbox export environment

ToolSandbox's historical dependency pins conflict with current model libraries.
Use its own environment to export task records, then load the JSONL in SHARK's
model environment. Use Python 3.11 for this historical runtime. Its `ccy==1.3.1`
dependency does not support Python 3.12. The pinned source revision is the one
archived with this work.

```bash
python3.11 -m venv .venv-toolsandbox
source .venv-toolsandbox/bin/activate
python -m pip install 'git+https://github.com/apple/ToolSandbox.git@165848b9a78cead7ca7fe7c89c688b58e6501219'
python -m pip install -e . --no-deps
shark-data toolsandbox --seed 0 --export /path/to/toolsandbox-paper91.jsonl
```

The live loader constructs the official stateful scenarios at the archived
reference time 2024-01-15 12:00:00, selects all 91 non-RapidAPI task IDs, and loads
their `all_tools` variants, exactly as in the historical manifest. No model or real tool execution is needed just
to export them. API-backed tools and the official executor require their own
runtime setup when actually running episodes. Do not upload API keys.

## Storage and permissions

For the original ToolSandbox + model runner, use Python 3.11 and install
`python -m pip install -e '.[models,toolsandbox,dev]'` in a separate environment.
Check out the pinned ToolSandbox source and add its root to `PYTHONPATH` rather
than installing its full historical model-client dependency lock into this
modern Transformers environment. The `toolsandbox` extra supplies the required
scenario/evaluator dependencies. The original executor loop uses an
OpenAI-compatible endpoint. Follow your compute provider's endpoint policy.

For the original benchmark scripts in one environment, follow
[NATIVE_RUNS.md](NATIVE_RUNS.md). ToolHop's function runtime is included. The
original `run_bfcl_executor_pair` script requires a complete official BFCL
checkout with its stateful engine, handlers, and checker. Use `BFCL-stream.zip`
for the original v4 data. No separate checker-only utility is distributed.

Use a data-disk path for `--root` and optionally set `HF_HOME` on the same disk.
No command modifies SSH, proxies, shared server configuration, or GPU jobs.
Llama is gated and requires the user's own approved account. Credentials remain
in the normal HF credential store or environment, never in download receipts.
Base-model license terms still apply. ToolHop data attribution follows its
upstream card. BFCL attribution and license are bundled with the derived data.
