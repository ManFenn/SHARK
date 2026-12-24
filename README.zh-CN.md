# [AAAI 2027] SHARK: A Sequential Head for Agentic Roadmaps over Evolving ToolKits

[English](README.md) | **简体中文**

[论文 PDF](https://github.com/ManFenn/SHARK/blob/main/SHARK.pdf) | [最小源码 ZIP](https://github.com/ManFenn/SHARK/releases/download/BFCL-stream/SHARK-code.zip)

这个最小源码包保留三套数据的加载与测评。只内置 ToolSandbox 的 teacher prompt；ToolHop 仍可采样，需自行传入 prompt 文件。

SHARK 给冻结的工具调用模型加上一个顺序规划头。新增工具时，可以用递归最小二乘更新规划头，无需回放旧任务。

## 本章核心idea

[图 1：SHARK 方法概览](https://github.com/ManFenn/SHARK/blob/main/assets/shark-overview.png)

1. **教师提案，学生验证。** 外部教师提出候选工具序列。冻结的学生模型把每条去重后的候选当作参考，在环境里实际执行任务，再由评测环境给执行轨迹打分。Positive-hard 对每个任务只保留得分最高且为正的候选计划。
2. **拟合规划头。** 每个工具对应一个独立的动作 token。把选中的计划拆成「已规划的前缀 → 下一个动作」训练样本，最后一项预测计划结束。SHARK 基于学生模型的冻结特征，用岭回归拟合 ACIL head。
3. **先规划，再执行。** ACIL head 用冻结的学生模型主干预测工具序列。同一个学生模型再用原有的语言模型头执行任务，计划只作参考。执行器仍自行生成参数，并可根据工具返回调整计划。部署时不需要教师。

[图 2：SHARK 推理流程](https://github.com/ManFenn/SHARK/blob/main/assets/shark-inference.png)

**小例子。** 以设置提醒为例，SHARK 查表把动作 token 换成工具名，再把路线提示拼到用户消息末尾。下面的编号仅作示意，提示也作了简写。

```text
动作 token: <|action_0017|> -> <|action_0004|> -> <|action_plan_end|>
查表结果:    datetime_info_to_timestamp -> add_reminder

<ACTION_GUIDANCE>
Likely tool pipeline: datetime_info_to_timestamp -> add_reminder
Treat this as a non-binding global plan, not a script.
</ACTION_GUIDANCE>
```

路线只给执行器一个提示，不直接发起工具调用。不同框架只需传入这段文本，原有的工具执行流程不变。

> [!TIP]
> **小样本适配。** 当执行器验证通过的规划轨迹很少或很相似时，SHARK 的规划增益可能有限。冻结的前缀特征可能只覆盖特征空间中的少数方向，导致有效秩偏低。岭正则能保证方程有解，但不能补充未覆盖方向上的监督。建议优先收集更多样的已验证规划，而不是重复相似前缀。早期非 Codex 迭代，仅 GPT Web 的半古法科研工作，改进空间比较大，比较挑任务。

## 快速开始

在源码目录中运行，需要 Python 3.11。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[download]'

export SHARK_ASSETS=/path/to/shark-assets
shark-assets qwen3-4b toolhop --download --root "$SHARK_ASSETS"
shark-data toolhop --path "$SHARK_ASSETS/toolhop/data/ToolHop.json"
```

模型和 ToolHop 数据从 Hugging Face 下载。运行 `shark-assets --list` 查看可下载的模型。加载 ToolSandbox 请按 [ToolSandbox 环境配置](docs/ASSETS.md#toolsandbox-export-environment)操作。

## 数据与测评

| Benchmark | 数据与运行入口 |
|---|---|
| ToolHop | 论文实验使用 990 道任务。Teacher 采样需自带 `--prompt-file`；保留无提示及使用 SHARK 计划的测评。见 [ToolHop 实验](docs/NATIVE_RUNS.md#toolhop)。 |
| ToolSandbox | 91 个开放全部工具的场景。见 [ToolSandbox 实验](docs/NATIVE_RUNS.md#toolsandbox)。 |
| BFCL-stream | 基于 BFCL v4 multi-turn base 构建的持续工具学习数据流。见 [BFCL 实验](docs/NATIVE_RUNS.md#bfcl)。 |

下载 [BFCL-stream.zip](https://github.com/ManFenn/SHARK/releases/download/BFCL-stream/BFCL-stream.zip)，其中包含固定的会话划分与三套更新安排。三套安排共享同一个初始阶段，后续工具分 **3、16 或 76 次**引入。不需要另下 BFCL 原始数据。

```bash
unzip BFCL-stream.zip -d "$SHARK_ASSETS"
shark-data bfcl --path "$SHARK_ASSETS/BFCL-stream" --updates 3
```

将 `--updates` 改为 `16` 或 `76` 可切换设置。[复现指南](docs/NATIVE_RUNS.md)提供原版实验入口和一套 `seed=0` 配置。数据划分与统计口径见 [BFCL-stream 说明](docs/BFCL_STREAM.md)。

## 许可证

SHARK 代码采用 [MIT 许可证](LICENSE)。BFCL-stream 保留[上游数据许可](NOTICE.md)。
