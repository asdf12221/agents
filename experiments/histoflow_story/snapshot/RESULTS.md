# 已有证据 · 36d 定位器

来自仓库 e250568 的 A+D 汇总。每模型 600 个污染样本及配对干净视图，328 个测试 seed，训练种子 42、43、44，140 epochs。命中率和 AUROC 以百分数显示，差值以百分点显示。点击模型名可追溯原始 JSON。

## 定位与轨迹区分

| 模型 | 最高非 HistoFlow 基线 | 基线 Hit@1 | Point | Seq | Dual | Dual 轨迹 AUC | Dual−Point | Dual−基线及 95% CI |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [qwen4b](https://github.com/asdf12221/agents/blob/e2505686295346c36e35ab350a02847473450a38/results/icml_v2_cache/qwen4b/module_a_36d_summary.json) | A5_GMM | 69.50 | 78.61 | 69.17 | 82.89 | 89.67 | 4.28 | 13.39 [9.51, 17.32] |
| [qwen8b](https://github.com/asdf12221/agents/blob/e2505686295346c36e35ab350a02847473450a38/results/icml_v2_cache/qwen8b/module_a_36d_summary.json) | A6_Autoencoder | 73.00 | 84.44 | 72.50 | 87.11 | 92.59 | 2.67 | 14.11 [10.38, 17.78] |
| [hermes3_8b](https://github.com/asdf12221/agents/blob/e2505686295346c36e35ab350a02847473450a38/results/icml_v2_cache/hermes3_8b/module_a_36d_summary.json) | A6_Autoencoder | 69.22 | 77.56 | 74.22 | 81.50 | 90.46 | 3.94 | 12.28 [8.45, 16.15] |
| [llama31_8b](https://github.com/asdf12221/agents/blob/e2505686295346c36e35ab350a02847473450a38/results/icml_v2_cache/llama31_8b/module_a_36d_summary.json) | A6_Autoencoder | 78.11 | 81.50 | 77.17 | 85.50 | 93.17 | 4.00 | 7.39 [3.95, 10.91] |
| 宏平均 | 逐模型选择 | 72.46 | 80.53 | 73.26 | 84.25 | 91.47 | 3.72 | — |

区间来自原始按 seed 聚类的配对分析。最强基线在同批开发数据上选出，区间未修正选择偏差。宏平均是模型等权平均，不能把模型视作四份独立测试集。
## 类型差异

| 模型 | Wrong P | Wrong S | Wrong D | Insuff P | Insuff S | Insuff D | Insuff S−P |
| --- | --- | --- | --- | --- | --- | --- | --- |
| qwen4b | 83.43 | 64.41 | 85.78 | 71.68 | 76.02 | 78.73 | 4.34 |
| qwen8b | 88.42 | 68.08 | 89.36 | 78.73 | 78.86 | 83.88 | 0.14 |
| hermes3_8b | 83.90 | 71.56 | 85.78 | 68.43 | 78.05 | 75.34 | 9.62 |
| llama31_8b | 88.14 | 78.81 | 92.00 | 71.95 | 74.80 | 76.15 | 2.85 |

P、S 同时改变 Copula 和历史编码，不能据此把差异归因于时序。Hermes 上 Insufficient 的融合低于单独的 Sequence。
## 名义 10% 门控

| 模型 | 风险校准组数 | 干净组触发率 % | 污染组触发率 % |
| --- | --- | --- | --- |
| qwen4b | 25 | 6.00 | 71.04 |
| qwen8b | 25 | 7.52 | 84.86 |
| hermes3_8b | 25 | 5.79 | 73.68 |
| llama31_8b | 25 | 5.08 | 85.67 |

对每个 seed 取轨迹最大值，再对三个训练种子平均。触发率不等于工具调用误伤率。最小可达 p 为 1/26，1% 档不可用。
