# 为什么正确证据会失去对大语言模型决策的控制力？

*Why Does Correct Evidence Lose Control of LLM Decisions?*

## 本轮主线 · 恢复 Agent 对证据来源的控制

[上一阶段四模型证据](results/ACTION_CONTROL.md) · [方案 3、4、5 和预设判据](action_control/README.md) · [实验入口](run_action_control.py) · [当前进度](STATUS.md)

**[F1–F15 研究发现与实验操作](results/SOURCE_CONTROL_FINDINGS.md)** · [四模型 pilot-345](results/action_control/) · [只读复算](results/review_findings.py)

当前请求换了来源，工具参数是否跟着切换？进一步交换历史中的来源顺序，成功还能保持吗？四模型先导已完成。在 Back 上，Qwen3-8B 的 Direct 将完整双对从 21 提高到 32 /256，事后配对的跨顺序全对仍为 0/128。Hermes 对应的跨顺序全对从 51 增至 61 /128。三个预设主臂均未通过整套筛选，尚未完成独立验证。

~~~bash
bash run_action_control_suite.sh smoke
bash run_action_control_suite.sh pilot
~~~

默认按四个模型顺序执行，紧凑结果为 `outputs/action_control/pilot-345.zip`。先在一个模型检查可在命令末尾加 `models/Qwen3-8B`。

## 历史轮次 · 布局偏好何时形成，错误何时还可逆？

[上轮四模型复核](results/CONTROL_PILOT.md) · [修正后的四格估计](results/LAYOUT_CORRECTED.csv) · [研究叙事与预设检验](layoutpath/README.md) · [运行和交付](layoutpath/RUN.md) · [实验入口](run_layoutpath.py)

该轮分开干预处理请求时和预测数字时的历史读取，在同一对输入上切断并回放候选方向，再用相同剂量检验四个深度的可逆性。[四模型 pilot](results/layoutpath/) 已上传。循环平移分支已归档。

~~~bash
bash run_layoutpath_suite.sh smoke
bash run_layoutpath_suite.sh pilot
python pack_control.py --out outputs/layoutpath --stage pilot --dest layoutpath_pilot.zip
~~~

## 历史轮次 · 偏好放大和请求控制

[上轮先导复核](results/COMPETITION_PILOT.md) · [本轮叙事与 12 项预设检验](controlprobe/README.md) · [运行与结果交付](controlprobe/RUN.md) · [独立移头实验](https://github.com/asdf12221/agents/tree/codex/head-boundaries)

上轮对同一批任务实施双向偏好操纵、布局缓存互换、等剂量请求和顺序成分干预。[实测结果](results/CONTROL_PILOT.md)已复核。历史 hist_interaction 字段作废，使用 [repair_layout.py](repair_layout.py) 复算。

~~~bash
bash run_control_suite.sh smoke
bash run_control_suite.sh pilot
~~~

## 上轮实验 · 自然选择、位置偏向与双向因果干预

[上轮四模型复核](results/WRITEPATHS_PILOT.md) · [研究叙事与预定检验](competition/README.md) · [运行和结果归档](competition/RUN.md) · [独立循环移头实验](https://github.com/asdf12221/agents/tree/codex/head-permutation/headshift)

上轮[自然实验](competition/README.md)与[头分配实验](headshift/README.md)已完成四模型 pilot。旧实验复现命令如下。

~~~bash
bash run_competition_suite.sh smoke
bash run_competition_suite.sh pilot
~~~

## 上一轮实验 · 哪些写入让错误消退，哪些计算抵消纠错？

[上轮四模型复核](results/RECOVERY_PILOT.md) · [研究叙事、假设与反证](writepaths/README.md) · [运行与结果归档](writepaths/RUN.md) · [代码入口](run_writepaths.py)

上轮定位到后段 MLP。[本轮 64 任务先导复核](results/WRITEPATHS_PILOT.md)中，去直接读出的低维方向未稳定阻断人工纠错。后段注意力和 MLP 写入对早晚来源偏好呈相反影响。逐头修正量循环平移在 4B、8B 上反向，尚待独立验证。

~~~bash
python -m pip install -r requirements.txt
bash run_writepaths_suite.sh smoke
bash run_writepaths_suite.sh pilot
~~~

## 上一轮实验 · 哪些内部计算让控制恢复？

[上轮 32 任务复核](results/RETENTION_PILOT.md) · [研究问题与预定检验](recovery/README.md) · [跨模型运行与交付](recovery/RUN.md) · [代码入口](run_recovery.py)

上一轮共同失控的 21 对请求中，4B 最终恢复 3 对，8B 恢复 14 对。[本轮 48 任务复核](results/RECOVERY_PILOT.md)中共同失控的 33 对分别恢复 0 和 17 对，只有 18 个任务。干预支持后段 MLP 参与两种恢复，尚不能判定为同一条回路。4B 的接口反转主要随修正量来源迁移。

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
