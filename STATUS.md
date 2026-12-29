# 研究进度

**v6 实验进展**　[项目首页](README.md#method)介绍 Role F15。[五模型配对结果](https://github.com/asdf12221/agents/blob/fed0ba99d01acd2abb8e287a48dff02ccdf669d3/results/c8_d5/thermoloop_v6_pure/factorial_1640_summary.json)中，IN / OUT 分别救回 65/170、47/170 个诱发错误。该轮使用 v5 Replay0 作同批对照，代码和汇总见 [fed0ba9](https://github.com/asdf12221/agents/tree/fed0ba99d01acd2abb8e287a48dff02ccdf669d3)。下方保留原有三模型基线的复核记录。

**基线已冻结**　[HistoFlow C8-linked v2m + ThermoLoop v5 Dual-HR + SchemaGuard](baseline.json)。源代码与原始汇总来自 [e535a06](https://github.com/asdf12221/agents/tree/e535a0677ccd8ef1891e3c4edcbe9c5dfb44fab6)。这次整理只使用已有运行记录。分支和历史报告中推荐的 Clean、v4.5、C8+D5 及旧版四项 Study 仍作为对照或研究动机。

## 已经确认

- [同批实际生成](results/dual_hr/README.md)覆盖 CP 的 328 个任务族、三个模型、984 对。Dual-HR 同域比未干预多答对 34 个污染视图、1 个干净视图。干净侧包括 6 次救回和 5 次误伤。
- [逐条复核](results/dual_hr/induced.csv)的 83 个诱发失败中，同域 Top-1 命中 69，最终改写 45，修复 38。三项指标分别计数。跨域对应 29、23、19。
- [直接配对](results/dual_hr/paired.csv)中，同域 Dual-HR 与 Clean 的综合差为 +0.051 个百分点，任务族重采样 95% 区间为 [−0.102, +0.254]。保留两者。

## 解释结果时优先核查

1. **污染是否跨轮？** 同域多轮组 17 个诱发失败中有 12 个至少命中一轮，仅 4 个最终改写，均未救回。完整区间参照救回 12 个，同时改变范围、算子和回放。事件协同仍属假设。
2. **数据是否独立？** `fresh` 与本轮开发批次按任务族分离，往轮已评测。BFCL 与 IPI 有共享来源 ID。外部结果只评目标调用，未显示正迁移。
3. **训练和评测协议是否一致？** 读取[运行手册](docs/REPRODUCE.md)核对预计算分数与在线拟合的来源差异。缺少原始分数文件、模型修订号等信息时，分开记录新运行。

[实验沿革](docs/EXPERIMENTS.md) · [旧版进度](https://github.com/asdf12221/agents/blob/d3e320b8ef92edd2270a4ffbeabad6b279745f4d/STATUS.md) · [来源控制先导](results/README.md)
