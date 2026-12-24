# 证据索引

[后段模块与事件排名](../attention_mlp_checks/README.md)　原始数据来自 competition、controlprobe、histoflow_t。复算与待运行的补实验分开报告。

## 最新复核

[F1–F15 发现与操作总表](SOURCE_CONTROL_FINDINGS.md)贯穿提示、布局、相位、层间读出、推偏、锁定、缓存替换和在线纠错。运行 `python results/review_findings.py`，用 NumPy 从 [LayoutPath](layoutpath/) 与 [pilot-345](action_control/) 的紧凑表复核配对分差、候选覆盖、错误恢复和换序结果。最新数据截至 a701473，正式验证未完成。

[阶段总结与方法动机](ACTION_CONTROL.md)由 [review_action_control.py](review_action_control.py) 复算 [layoutpath](layoutpath/)、[writepaths](writepaths/) 和 [recovery](recovery/) 的四模型 pilot。保留自然完整调用、固定前缀、人工回放三类边界。[后续可行性协议](../action_control/README.md)另用未见任务。

[布局测量修正表](LAYOUT_CORRECTED.csv)由 [repair_layout.py](../repair_layout.py) 从四份 pilot-layout/pairs.csv 独立复算，每模型 512 对、64 个任务。使用标准四格交互和分方向变化。历史 hist_interaction 作废，原始数据未改写。[新实验协议](../layoutpath/README.md)的正式结果尚未产生。

[偏好放大、布局交换、成分可分离性与头边界](CONTROL_PILOT.md)复核 ae38cd8 的 [controlprobe](controlprobe/) 与 [boundaries](boundaries/)。用 [python results/review_control.py](review_control.py) 检查 86 个紧凑文件、16 个运行清单、30 份比较及四格交互，需 NumPy 与 pandas。逐任务原始压缩记录未上传。

[自然竞争、来源布局、双向干预与头平移](COMPETITION_PILOT.md)复核 8e515d7 的 [competition](competition/) 和 [headshift](headshift/) 下 12 份先导与 18 份跨模型比较。运行 [python results/review_competition.py](review_competition.py) 复算主区间及探索对比，需 NumPy 和 pandas。缺少原始压缩记录。

[后段写入与反转](WRITEPATHS_PILOT.md)核对[四模型紧凑结果](writepaths/)和 12 份跨模型报告。48 个发现任务、64 个留出任务。用 [python results/review_writepaths.py](review_writepaths.py) 复算均值、分母、主区间及偏好与移头对比，需 NumPy 和 pandas。缺少原始压缩记录与拟合方向文件。

[自然恢复与人工纠错](RECOVERY_PILOT.md)复核[四模型数据](recovery/)和六份比较，48 个共享任务，种子 1217402。运行 [python results/review_recovery.py](review_recovery.py) 复算主检验、分段依赖和接口交叉结果。仅有紧凑报告。

[控制的丧失、保持与恢复](RETENTION_PILOT.md)复核[上传版本 8e8f1b0](https://github.com/asdf12221/agents/commit/8e8f1b0c9240f01fa98d104f1dda6735da835d99)中的[四模型紧凑报告](retention/)。32 个共享任务，种子 1064102。另有两份 24 任务 legacy 重放。运行 [python results/review_retention.py](review_retention.py) 复算汇总、主检验、共同中途丧失与协议交互。未上传逐任务 JSON。

[来源选择与相邻层干预先导](MECHANISMS_PILOT.md)使用 [ca09a29](https://github.com/asdf12221/agents/commit/ca09a29756b997f9de07211639cc1161c1ac78c2) 的 24 个共享基础任务（957202）。8B 减 4B 的零跳 G 为 +26.82 个百分点，98.75% 区间 [17.71, 36.20]。Hermes native 和统一 plain 主检验未通过覆盖要求。运行 [python results/review_mechanisms.py](review_mechanisms.py) 检查逐对转移和模型差表。单模型干预只有汇总。

## 动力学先导及历史对照

[四批既有结果的 8B 与 4B 同任务比较](CROSS_MODEL.md)检查零跳、三跳及两者的模型差。零跳第一位布局带来的正确率增益，8B 比 4B 高 17.19–20.83 个百分点。这里是四个点估计的范围。自然轨迹与干预的独立验证见[新协议](../mechanisms/README.md)。

[动力学先导报告](DYNAMICS_PILOT.md)对应 [fe93f54](https://github.com/asdf12221/agents/commit/fe93f54b3f3796c250e4d2e9f10ac3f238768be7)，种子 843101。三个规模共享 32 个基础任务，H2 和 H4 有 16 个留出任务。8B 的 H2 生成数字与正确数字的读出增幅差为 +36.23 个百分点，98.75% 区间 [30.08, 43.07]。从仓库根目录执行 [`python results/review_dynamics.py`](review_dynamics.py) 可复算六张任务表的 10,482 个标量与区间。

## 上一轮复核

见[探索先导与主线复核报告](PILOT_REVIEW.md)。[0425b65](https://github.com/asdf12221/agents/commit/0425b652c9d08aacdda36d98b257d5a8f96ca51e) 已含三个规模的[探索先导](explorations/)（230511，每规模 24 个基础任务、五项）和[主线先导及复核](source_control/)（130901，每规模 24 个任务、十项。741293，每规模 96 个任务，8B 十项，4B 五项，1.7B 三项）。该报告优先于下文的早期批次快照。

从根目录运行 [`python results/review_pilot.py`](review_pilot.py) 可复算 55 张任务表、23,495 个标量的均值与区间。探索先导的 8B 三跳提示联合跟随率第一位减第二位为 +74.48 个百分点，95% 区间 [67.44, 81.25]。主线复核 8B 零跳减三跳的绑定分差为 +3.554，98.75% 区间 [2.883, 4.289]。两种布局交叉与按布局事后分组的结果见报告。

[分支复算](../explorations/history/README.md)包含布局分组、相位干预和提示敏感性，记录来自同一批先导。分支假设和新增运行说明见[探索索引](../explorations/README.md)。

[筛选后的历史发现](FINDINGS.md)只收录跨设置仍成立的评测结论。以下材料用于解释研究动机、查证先导和追溯原始记录。`confirm`、`pilot` 描述各自实验的批次。当前判断见 [STATUS.md](../STATUS.md)。

## 四项研究的先导结果（早期批次快照）

[上传批次](https://github.com/asdf12221/agents/commit/4f8c7e8ad5c6f761afe08bbb907a24430d27541c)中，Study 1–3 使用 native、gap 6、种子 130901。每个规模使用同一组 24 个任务。下表按基础任务等权汇总，方括号为预设对比的 98.75% 任务重采样区间。先导用于估计效应和检查设计。排除 4 题的 smoke 批次。

| Qwen3 | 来源绑定分差的零跳减三跳 | 三跳正确提示减占位提示的绑定分差 | 三跳相位对齐后向早移动的分差 |
|---|---:|---:|---:|
| [1.7B](source_control/Qwen3-1.7B/pilot-native-g6-s130901-n24/) | 2.38 [1.36, 3.55] | 3.42 [2.65, 4.24] | 10.26 [6.65, 13.82] |
| [4B](source_control/Qwen3-4B/pilot-native-g6-s130901-n24/) | 5.71 [3.60, 7.99] | 4.77 [2.86, 6.97] | 2.44 [1.14, 4.09] |
| [8B](source_control/Qwen3-8B/pilot-native-g6-s130901-n24/) | 3.51 [2.16, 5.19] | 12.13 [9.37, 14.93] | 6.36 [4.11, 9.16] |

**与旧实验重复的现象。** 零跳直接改问较早来源时，固定前缀下分数向早移动，但两次分数仍偏晚、两次调用也都选晚。旧实验 `strict_moving` 分别为 43、86、63 / 96 个任务。新 `core` 的 `d0/paired/strict_moving` 为 48、76、57 / 96 对请求，每个基础任务贡献四对。两批的来源绑定项也都从零跳到三跳下降。两批共用任务设计，不能据此推广到其他架构。

**三跳的实际调用。** 每个模型的 `rival` 有 96 组一致与冲突配对，`cue` 和 `rope` 各有 192 组配对。下表按条件列出次数。`rope` 的修复和误伤相对未干预基线，最右列按协议改与无关事件相位对齐比较。

| Qwen3 | 一致答对→冲突选竞争值 / 逆向 | 正确提示 / 占位 / 错误提示的正确数 | 正确提示修复 / 误伤 | 对齐目标修复 / 误伤 | 对齐目标减对齐无关的正确率差 [95% 区间] |
|---|---:|---:|---:|---:|---:|
| 1.7B | 42 / 0 | 107 / 96 / 75 | 17 / 6 | 19 / 23 | −1.0 pp [−4.7, 2.1] |
| 4B | 46 / 0 | 114 / 91 / 73 | 23 / 0 | 1 / 7 | −3.1 pp [−6.8, 0.0] |
| 8B | 50 / 0 | 162 / 98 / 30 | 65 / 1 | 12 / 16 | −3.1 pp [−7.8, 1.6] |

- 这几项三跳比较的无效率均为零。`rival` 的一致条件全部答对，冲突时的错误全部选了竞争值。不能仅凭该比较推断模型在一致时解析了来源。
- 8B [终点重接读出](source_control/Qwen3-8B/pilot-native-g6-s130901-n24/trace/readouts.json)在三跳请求末 L18 的 `terminal_rewire_response` 为 0.503。[同位置来源移植](source_control/Qwen3-8B/pilot-native-g6-s130901-n24/patch/summary.json)的 `source_contrast` 为 −0.009，98.75% 区间 [−0.037, 0.016]。两项均不足以认定此处已形成可用的来源信息。
- Study 4 的三来源覆盖以上三个规模，[五来源](source_control/Qwen3-1.7B/pilot-native-g6-s130901-n24/transfer5/summary.json)仅有 1.7B。所有已上传的深度与模板组合均为 `unmatched = 1`。例如 1.7B 三来源散文零跳的 `leading_exact` 为 97.7%，严格 `exact` 为零。需要逐条检查原始输出与停止条件。首段正确率不能替代完整输出正确率。

**复核范围。** 从仓库根目录运行 [`python results/verify_findings.py --pilot`](verify_findings.py)，需 NumPy。以各部件的 `summary.json` 和 `family_stats.csv` 为准。按[统计程序](../experiments/histoflow_h123/pollution_report.py)对 22 份任务表中的 3,252 个标量复算均值、95% 区间及有记录的主对比区间，均与汇总一致。压缩报告未含逐条生成、完整运行清单或每折读出。无法从这些汇总独立重判输出，迁移部分仅有汇总。

## 早期来源切换实验的逐任务证据

[来源切换实验](source_study/)使用相同的 96 个任务、种子 92417。每个模型的 `paired.csv` 有 96 × 4 个深度 × 2 个请求方向，共 768 行。每个来源下的 `summary.json` 还包括八格分解。原实验使用另一条指令单独回答来源字母。

| 模型 | 逐次记录 | 八格分解与区间 | 生成配置 |
|---|---|---|---|
| Qwen3-1.7B | [配对](source_study/qwen1_7b/confirm/run/paired.csv) | [汇总](source_study/qwen1_7b/confirm/run/summary.json) | [清单](source_study/qwen1_7b/confirm/run/manifest.json) |
| Qwen3-4B | [配对](source_study/qwen4b/confirm/run/paired.csv) | [汇总](source_study/qwen4b/confirm/run/summary.json) | [清单](source_study/qwen4b/confirm/run/manifest.json) |
| Qwen3-8B | [配对](source_study/qwen8b/confirm/run/paired.csv) | [汇总](source_study/qwen8b/confirm/run/summary.json) | [清单](source_study/qwen8b/confirm/run/manifest.json) |

从仓库根目录执行 `python experiments/histoflow_h123/pollution_history.py`。输出每个模型每个深度一行。`fixed_late` 是两次都选晚，`moving_in_fixed` 再要求分数顺请求移动，`strict_moving` 还要求固定前缀也两次严格偏晚。`factor_binding`、`factor_recency` 和 `entity` 从原始汇总读取，无法仅靠上述配对行还原全部格子。

## 辅助证据

- [E08 实体写入](counterflow/qwen1_7b/deep96/reports/E08_recruitment.json) 保留 1.7B 的写入增长汇总。`copy.families` 为 32。
- [D1 注意力重新分配](discovery/) 保留不同模型的 `write/effects.json` 和运行清单。[4B](discovery/qwen4b/pilot/write/effects.json) 与 [8B](discovery/qwen8b/pilot/write/effects.json) 的相邻层结果各来自 12 个任务。
- [D2 跨字段缓存移植](discovery/qwen1_7b/carry96/carry/effects.json) 保留 1.7B 的 96 组扩展及三个模型的先导。干预汇总用于设计新对照，原档缺少逐次输出。

## 新结果如何交接

本地缓存和中间文件留在 `outputs/source_control/`。需要纳入论文仓库的批次，按 `results/source_control/<模型>/<阶段与设置>/<部件>/` 单独保存。保留原始 `manifest.json`、`summary.json` 和可用的 `family_stats.csv`、`paired.csv`、`readouts.json`。同一批次附上实际命令、版本及必要的原始记录位置。分析时检查配对完整性、运行失败及有效任务数。

将新批次的相对路径、研究编号、阶段、独立任务数、关键估计和区间登记在本页。当前解释和下一步只更新 [STATUS.md](../STATUS.md)。调试输出与正式结果分开存放。
