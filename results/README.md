# 证据索引

**1.7B 闭环验证，提交 73f9471**　node01 的 `~/icml2027/results/histoflow-followup-73f9471/outputs/study/{fresh,check}/` 下，`rows/*.json`、`performance.csv` 与 `paired.csv` 记录逐来源行为及配对差。fresh 的原生、E0 融合、E5 Depth、E0 Flow 在污染侧正确数为 84、84、90、87（分母 136，三种修复均为 Strict）。两项主要比较的 Holm 校正 p 值分别为 0.141、0.375。check 相应为 63、67、64、65（分母 96，其中 95 对匹配定位特征）。旧 `shift/archive.csv` 与 `shift/scaling/*.json` 可用，原始 shift 未完成，预算实验和长度交叉实验待续跑。

**E56 的 1.7B pilot**　node01 上的 `~/icml2027/results/histoflow-e56-c259a1f/outputs/e56/results/qwen3_1.7b-pilot-s42/` 是本轮锚点，代码来自 [c259a1f](https://github.com/asdf12221/agents/tree/c259a1f1becce8f7ba87ff74886a0934aa95ecb6)。按 `generation.csv` 和 `rows/*.json`，96 个来源中污染侧原生行为正确 64 个，E0、E5、E6 融合加 Strict 各为 71、66、65 个。干净对而污染错有 16 对。仅 95 对可对齐定位特征。旧模型权重和逐条记录留在服务器，复核入口及单分支结论边界见[新协议](../experiments/e56_followup/README.md)。新一轮结果尚未登记。

[ThermoLoop v2 六份分组汇总](c8_d5/thermoloop_v2) 和 [探针汇总](c8_d5/probe_mech_v2) 是 v3 的开发依据。192 个基础任务跨 3 个模型，污染后新增错误共 52 次，单消息、整轮与 Strict 分别恢复 3、13、19 次。跨模型复用同一任务，汇总按基础任务聚类。参见 [v3 协议](../experiments/c8_d5/THERMOLOOP_V3.md)。v3 新结果待运行，已有报告中的熵规律、跨域优势及注意力头机制仍需验证。

[`c8_d5/c8_r4.json`](c8_d5/c8_r4.json) 是从 [4a72ecf 的四份旧表](https://github.com/asdf12221/agents/tree/4a72ecfabd5ed54c7a5d9a332af2371bf0d4cca7/results/agentflow_traj/final) 中直接提取的 `C8_Hybrid_Flow_Setk2/non_user` 参考值，供闭环脚本核对旧定位指标。没有新增生成结果。

[D5 已知污染位置实验](d5_gt/README.md)已核验 Qwen3-1.7B 的输入区间和配对分组。该审计只涉及数据和分词，不提供修复效果证据。

[筛选后的历史发现](FINDINGS.md)只收录跨设置仍成立的评测结论。以下材料用于解释研究动机、查证先导和追溯原始记录。`confirm`、`pilot` 描述各自实验的批次。当前判断见 [STATUS.md](../STATUS.md)。

## 四项研究的先导结果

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
