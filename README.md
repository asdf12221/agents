# HistoFlow · 单分支修复与跨域排序

当前分支 `exp/histoflow-repair-transfer-17b`。在 Qwen3-1.7B 上检验三个问题。E5 Depth 和 E0 Flow 能否提高真实工具调用的行为正确率？E6 为什么会优先选原有回执？交换两条调用的长度后，定位和修复能否保持？

[研究设计与判读规则](experiments/e56_followup/README.md) · [运行入口](run_e56_followup.sh) · [证据索引](results/README.md) · [当前进度](STATUS.md)

在 node01 使用已完成的 E56 训练目录，输出另存。正在运行时不要重复启动。

```bash
export E56_WORK="$HOME/icml2027/results/histoflow-e56-c259a1f/outputs/e56"
export OUT="$PWD/outputs/e56_followup"
train-run bash run_e56_followup.sh
```

先读 `$OUT/study/fresh/paired.csv` 和 `performance.csv`。主比较是两种单分支各自对 E0 融合的 Strict 实际生成。再读 `shift/receipt_differences.csv` 和 `stress/crossover.csv`。只在对应阶段生成 `complete.json` 后解读完整数据。技术小测和旧 pilot 不进入主比较。

## 上一轮 · E5 同域补充与 E6 历史行为采样

原分支 `exp/histoflow-e5-e6`。只改变 C8 的干净训练历史。E5 在 5,000 条 Nemotron 历史上加入 1,000 条与已知评测来源隔离的 APIGen 历史。E6 在 Nemotron 中按五类历史行为选 5,000 条。六组定位器共享原来的校准数据、D5 和评测样本。

[实验协议、数据出处和结果口径](experiments/e56/README.md) · [本地构造统计](experiments/e56/pool_audit.json) · [训练入口](experiments/e56/run.py) · [研究进度](STATUS.md)

在 node01 仓库根目录执行。首次自动准备数据，默认 Qwen3-1.7B、种子 42、96 个 pilot 来源。中断后重复相同命令。

```bash
bash run_e56.sh
```

训练完成后查看 `outputs/e56/results/qwen3_1.7b-pilot-s42/` 中的 `detection.json`、`localization.csv`、`generation.csv` 和 `contrasts.csv`。1.7B pilot 已完成。

## 上一轮 · 错误信息继承与 MLP 放大

原分支为 `exp/histoflow-inheritance-mlp`。[两组实验的假设、对照与运行说明](experiments/implicit_history/README.md) · [入口](experiments/implicit_history/run.py) · [进度](STATUS.md)

分别检验历史事件在生成参数时是否出现异常的影响变化，以及给定同等读取信号后 MLP 的局部响应是否异常。两组各自训练和排名，共用原版 C8 候选和 D5 单轮修复。真实模型结果待运行。

在 node01 的仓库根目录运行以下命令，默认使用 Qwen3-1.7B、ContextPollute 的 96 个 pilot 家庭和两组实验。

```bash
bash run_implicit_history.sh
```

输出在 `outputs/implicit-qwen3_1.7b-pilot-both/`。中断后同命令加 `--resume`。先核对 `coverage.csv`，再查看 `behavior.csv`、`paired_pp.csv`、`localization.csv`、`echo.csv` 和 `mechanism.csv`。

## 上一轮 ThermoLoop v3

[本轮实验协议与全部命令](experiments/c8_d5/THERMOLOOP_V3.md) · [配对实验入口](experiments/c8_d5/run_thermoloop_v3.py) · [单条调用](experiments/c8_d5/thermoloop.py) · [最新状态](STATUS.md)

定位器沿用 [HistoFlow C8](experiments/c8_d5/turn_rank.py)。在同一批干净历史上比较原版 `c8`、整轮留出 `c8_masked`、再加入调用与回执轨迹条件的 `c8_linked`。三版共享原始 NLL 分支，排名在生成前固定。默认用 `c8_linked` 验证修复，也可用 `--locator c8` 切回原版。真实模型结果待运行。

在分支根目录用 node01 的资源先跑 Qwen3-1.7B 的 96 对。以下命令同时比较定位与修复，旧版 v3 目录不能续跑。

```bash
~/icml2027/.envs/commcp/bin/python -m experiments.c8_d5.run_thermoloop_v3 \
  --root ~/icml2027/projects/steering-agent --model qwen3_1.7b \
  --batch pilot --regimes in out --full --out outputs/hf-v3-17b-pilot
```

只测定位时将 `--full` 换成 `--rank-only` 并另选输出目录。读 `c8_event_metrics.csv` 比单消息命中率与误报，读 `localization.csv` 比整轮命中率，尤其看有实际选择空间的 `choice` 子集。完整运行后核对 `v2_replay.json`，看 `comparison.md` 和 `paired_delta.csv` 判断固定修复时更换定位器是否有净收益。中断后同命令加 `--resume`。

## 原始 HistoFlow C8 + D5 v2

[闭环代码](closed_loop.py) · [运行参数与代码示例](experiments/c8_d5/README.md)

从仓库根目录运行。沿用 node01 上的模型、历史缓存和评测器，默认跑原始模型与闭环各一组，按旧版首批 96 对任务比较。

```bash
python closed_loop.py --root ~/icml2027/projects/steering-agent --model qwen3_1.7b --batch pilot --out outputs/c8-d5-17b-pilot
```

单条历史通过 `HistoFlowD5.generate(messages, tools)` 调用。批量模式输出 `comparison.md`、`summary.csv`、`paired_delta.csv` 与逐条结果。加 `--compare` 可运行旧 D3 对照。

## 原研究基线

### 为什么正确证据会失去对大语言模型决策的控制力？

*Why Does Correct Evidence Lose Control of LLM Decisions?*

[当前进度](STATUS.md) · [研究主线](experiments/histoflow_h123/SOURCE_CONTROL.md) · [实验协议](experiments/histoflow_h123/SOURCE_CONTROL_RUN.md) · [筛选后的发现](results/FINDINGS.md) · [证据索引](results/README.md) · [代码地图](experiments/histoflow_h123/README.md)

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
