# [AAAI 2027] SHARK: A Sequential Head for Agentic Roadmaps over Evolving ToolKits

**English** | [简体中文](README.zh-CN.md)

[Paper (PDF)](https://github.com/ManFenn/SHARK/blob/main/SHARK.pdf) | [Minimal source ZIP](https://github.com/ManFenn/SHARK/releases/download/BFCL-stream/SHARK-code.zip)

This minimal source package keeps data loading and evaluation for all three
benchmarks. Only ToolSandbox ships a teacher prompt. ToolHop sampling accepts
a prompt file supplied by the user.

SHARK adds a sequential planning head to a frozen tool-calling LLM. The planning head can learn newly released tools through recursive least squares without replaying earlier tasks.

## Core Idea

[Figure 1: SHARK overview](https://github.com/ManFenn/SHARK/blob/main/assets/shark-overview.png)

1. **Propose and verify.** An external teacher proposes tool sequences. The frozen student uses each distinct candidate as a guide while executing the task. The environment scores the resulting rollout. Positive-hard keeps the highest-scoring candidate per task if its score is positive.
2. **Fit the planning head.** Each tool maps to one auxiliary action token. The selected plan yields prefix-to-next-action targets, including a plan-end target. SHARK fits the ACIL head by ridge regression on the student's frozen features.
3. **Plan, then execute.** The ACIL head uses the frozen student backbone to predict a tool sequence. The same student uses its native LM head to execute the task, treating the plan as advice. It still generates arguments and can revise the plan based on tool observations. The teacher is not needed at deployment.

[Figure 2: SHARK inference](https://github.com/ManFenn/SHARK/blob/main/assets/shark-inference.png)

**Example.** For a reminder task, SHARK looks up the action tokens in its tool registry and appends the rendered roadmap to the user message. The token IDs are illustrative and the prompt is shortened.

```text
Tokens: <|action_0017|> -> <|action_0004|> -> <|action_plan_end|>
Lookup: datetime_info_to_timestamp -> add_reminder

<ACTION_GUIDANCE>
Likely tool pipeline: datetime_info_to_timestamp -> add_reminder
Treat this as a non-binding global plan, not a script.
</ACTION_GUIDANCE>
```

The roadmap is a hint, not a tool call. Different frameworks can pass it as text while keeping their own tool execution loops.

> [!TIP]
> **Few-shot adaptation.** SHARK's planning gains can be limited when only a few diverse, executor-validated plans are available. The frozen prefix features may span only a small part of the feature space. Ridge regularization keeps the fit well-defined but cannot supply supervision in directions the data do not cover. Collecting more diverse validated plans is more useful than repeating similar prefixes. Early iterations were a partly old-school research effort, done without Codex and with GPT on the web as the only AI aid; the method has plenty of room for improvement and is quite task-dependent.

## Quick Start

From the source directory, use Python 3.11.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[download]'

export SHARK_ASSETS=/path/to/shark-assets
shark-assets qwen3-4b toolhop --download --root "$SHARK_ASSETS"
shark-data toolhop --path "$SHARK_ASSETS/toolhop/data/ToolHop.json"
```

Models and ToolHop are downloaded from Hugging Face. Use `shark-assets --list` to see available models. To load ToolSandbox, follow the [ToolSandbox setup](docs/ASSETS.md#toolsandbox-export-environment).

## Benchmark Evaluation

| Benchmark | Data and entry point |
|---|---|
| ToolHop | 990 tasks in the paper protocol. Teacher sampling requires `--prompt-file`; native evaluation works with or without supplied SHARK plans. See the [ToolHop experiment](docs/NATIVE_RUNS.md#toolhop). |
| ToolSandbox | 91 all-tools scenarios. See the [ToolSandbox experiment](docs/NATIVE_RUNS.md#toolsandbox). |
| BFCL-stream | Continual tool releases derived from BFCL v4 multi-turn base. See the [BFCL experiment](docs/NATIVE_RUNS.md#bfcl). |

Download [BFCL-stream.zip](https://github.com/ManFenn/SHARK/releases/download/BFCL-stream/BFCL-stream.zip) for the fixed conversation splits and all three schedules. They share one Startup and release the remaining tools in **3, 16, or 76 updates**. No separate BFCL data download is needed.

```bash
unzip BFCL-stream.zip -d "$SHARK_ASSETS"
shark-data bfcl --path "$SHARK_ASSETS/BFCL-stream" --updates 3
```

Set `--updates` to `16` or `76` to select another schedule. The [reproduction guide](docs/NATIVE_RUNS.md) gives the original experiment entry points and one `seed=0` configuration. See the [BFCL-stream specification](docs/BFCL_STREAM.md) for split and scoring details.

## License

SHARK code is available under the [MIT License](LICENSE). BFCL-stream retains its [upstream license](NOTICE.md).
