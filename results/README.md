# 证据索引

当前目录保留支撑研究主线的历史数据。原实验路径中的 `confirm` 和 `pilot` 只描述当时的批次。四项研究的进度见 [STATUS.md](../STATUS.md)。

## 逐任务证据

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
