# 为什么正确证据会失去对大语言模型决策的控制力？

*Why Does Correct Evidence Lose Control of LLM Decisions?*

## 本轮实验 · 哪些内部计算让控制恢复？

[上轮 32 任务复核](results/RETENTION_PILOT.md) · [研究问题与预定检验](recovery/README.md) · [跨模型运行与交付](recovery/RUN.md) · [代码入口](run_recovery.py)

同时在 L24 双对、L29 失去控制的 21 对请求中，4B 最终恢复 3 对，8B 恢复 14 对。这 21 对只来自 13 个任务。本轮在独立任务上检验后段 MLP 是否参与自然恢复，区分路由干预的作用，匹配错误余量，并交叉交换输入格式、答案前缀与注意力修正量。尚无本轮预训练模型结论。

~~~bash
python -m pip install -r requirements.txt
python run_recovery.py --models models/Qwen3-8B models/Qwen3-4B --study natural --stage smoke
python run_recovery.py --models models/Qwen3-8B models/Qwen3-4B --study bridge --stage smoke
~~~

## 上一轮实验 · 控制的丧失、保持与恢复

[研究叙事与四项检验](retention/README.md) · [运行、测量与交付](retention/RUN.md) · [上轮 24 任务复核](results/MECHANISMS_PILOT.md)

上一轮 4B 和 8B 到 L24 都呈现双向正确偏好的 47 对请求中，最后完整调用双对分别为 11 和 32 对。[新一轮 32 任务复核](results/RETENTION_PILOT.md)中两模型共同起点的 56 对请求最终分别双对 18 和 46 对。路由干预在 4B 原生调用上有收益，换到统一文本后反向。

~~~bash
python -m pip install -r requirements.txt
python cross_retention.py models/Qwen3-8B models/Qwen3-4B models/Hermes-3-Llama-3.1-8B --stage smoke --audit
python cross_retention.py models/Qwen3-8B models/Qwen3-4B models/Hermes-3-Llama-3.1-8B --stage smoke
~~~

## 上一轮实验 · 来源选择与后层干预

[研究叙事、实验与反证](mechanisms/README.md) · [已有四批数据的跨模型配对结果](results/CROSS_MODEL.md) · [上轮复核](results/DYNAMICS_PILOT.md)

优先运行自然前缀追踪。每个模型依次加载到同一张卡。先导后再决定独立复核样本量。

~~~bash
python -m pip install -r requirements.txt
python cross_mechanisms.py models/Qwen3-8B models/Qwen3-4B --stage smoke --audit --parts track bridge joint
python cross_mechanisms.py models/Qwen3-8B models/Qwen3-4B --stage smoke --parts track bridge joint
python cross_mechanisms.py models/Qwen3-8B models/Qwen3-4B --stage pilot --parts track
python run_mechanisms.py --model models/Qwen3-8B --stage pilot --parts bridge joint
~~~

三部件分别跟踪请求控制逐对变化、检验来源到数字的注意力路径、区分相邻层方向反转与实际抵消。完整运行会写入 `outputs/mechanisms/`。已上传的先导结果为精简报告。

## 上一轮实验 · 当答案逐渐确定时，请求还在控制选择吗？

[H1–H4 叙事与实验协议](dynamics/README.md) · [上一轮复核](results/PILOT_REVIEW.md) · [运行入口](run_dynamics.py)

本分支追踪逐层请求控制、生成数字与正确数字的读出差异、证据干预的可改变性、近期状态变化的预测价值。先从仓库根目录运行以下命令。使用本地模型目录。

~~~bash
python -m pip install -r requirements.txt
python run_dynamics.py --model models/Qwen3-8B --stage smoke --audit
python run_dynamics.py --model models/Qwen3-8B --stage smoke
python run_dynamics.py --model models/Qwen3-8B --stage pilot
~~~

默认先导 32 个基础任务。只运行 H1、H2、H4 时加 `--parts trace`，单独运行 H3 时加 `--parts edit`。保留 `outputs/dynamics/Qwen3-8B/pilot-native-g6-s843101-n32/` 下的两份压缩包和原目录。

## 原有研究与证据

[分支探索与候选](explorations/README.md) · [当前进度](STATUS.md) · [研究主线](experiments/histoflow_h123/SOURCE_CONTROL.md) · [实验协议](experiments/histoflow_h123/SOURCE_CONTROL_RUN.md) · [筛选后的发现](results/FINDINGS.md) · [证据索引](results/README.md) · [代码地图](experiments/histoflow_h123/README.md)

同一个物品，较早的来源 B 给出 6，较晚的来源 A 给出 1。用户明确改问 B，模型对 1 的偏好减弱了，提交的参数却仍是 1。[查看这个真实样本](results/source_study/qwen4b/confirm/run/paired.csv)

我们研究冲突历史如何影响工具调用。**当请求足以改变分数，却不足以改变选择，哪一步出了问题？** 四项研究分别检验候选竞争、来源信息的使用、位置与写入的影响，以及结论能否跨任务成立。

## 研究路线

| 研究 | 核心问题 | 关键比较 | 运行分组 |
|---|---|---|---|
| 1 · 污染的形成 | 哪条历史引发了新增误选？ | 请求切换、三个有效数字互换、逐层轨迹 | `s1` |
| 2 · 来源的使用 | 来源没有算对，还是算对后没有用上？ | 固定选择符重接路由，独立改变供体来源、数字和位置 | `s2` |
| 3 · 竞争的偏向 | 为什么一个候选会长期占优？ | 物理次序、缓存 K 相位与注意力重分配 | `s3` |
| 4 · 适用范围 | 换掉双来源和单数字后还成立吗？ | 三到五来源、多 token 值、两种文本模板 | `s4` |

这里的正确性取决于当前请求。换一个请求，原本的干扰项可能就是答案。每项研究都分开报告固定前缀下的候选分差和可获得的实际生成表现。主假设、替代解释和推翻条件见[研究主线](experiments/histoflow_h123/SOURCE_CONTROL.md)。

## 从这里开始

从仓库根目录运行，建议 Python 3.11 或 3.12。以下命令只依赖标准库。

~~~bash
python run.py --help
python -m unittest discover -s tests
python experiments/histoflow_h123/pollution_history.py
~~~

使用本地 Qwen3 模型开展实验。先审计输入，再用少量任务确认运行环境。默认推理使用单张支持 BF16 的 GPU。

~~~bash
python -m pip install -r requirements.txt
python run.py --model models/Qwen3-1.7B --stage smoke --parts all --audit
python run.py --model models/Qwen3-1.7B --stage smoke --parts core rival cue
~~~

已完成的先导、正式验证前的检查项和未完成工作以 [STATUS.md](STATUS.md) 为准。启动器支持按任务续跑，默认将本地输出写到 `outputs/source_control/`。提交实验结果时按[证据索引](results/README.md)保存出处。

## 协作入口

- 研究讨论先看 [STATUS.md](STATUS.md)，改实验时对照[协议](experiments/histoflow_h123/SOURCE_CONTROL_RUN.md)与[代码地图](experiments/histoflow_h123/README.md)。
- AI 协作约定见 [AGENTS.md](AGENTS.md)。`main` 是当前论文的工作基线。
- 需要追溯其他探索时，可查阅[整理前的完整快照](https://github.com/asdf12221/agents/tree/76c16518cb921c5367dd85eae68c175e337676cb)。归档标签为 `archive/histoflow-before-source-control`。
