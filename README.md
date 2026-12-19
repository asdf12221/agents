# HistoFlow · 多轮工具调用中的历史污染定位与可逆干预

[实验计划](docs/EXPERIMENT_PLAN.md) · [五模型定位结果](results/histoflow_v4_5model_leaderboard.txt) · [维度消融](experiments/contextpollute_histoflow_v4_dim_ablation/) · [快速复现](#快速复现) · [历史实验](#历史实验)

一次错误的工具调用可能同时包含错误建议和下一轮需要的订单号。Agent 能否忽略错误建议，又在需要时找回订单号？本仓库研究如何在冻结基座模型的条件下，识别可能误导当前决策的历史片段，并在推理期调节它们的影响。

**当前研究**　[为什么正确证据会失去对大语言模型决策的控制力？](experiments/histoflow_h123/SOURCE_CONTROL.md) 旧实验中，Qwen3-4B 在 96 组直接请求里有 92 组两次都选靠后的记录，其中 91 组的候选分数仍随请求向正确方向移动。新一轮用冲突对照、来源状态移植、位置干预和跨模板迁移区分可能的原因。[四项研究运行协议](experiments/histoflow_h123/SOURCE_CONTROL_RUN.md) · [复算旧结果](experiments/histoflow_h123/pollution_history.py)

**定位器实验 · 2026-12-16**　HistoFlow v4 已完成五模型定位器对照。三个模型的维度消融显示，36d 版本的平均 Hit@1 为 85.39%，71d 为 84.78%。[查看实验顺序与判据](docs/EXPERIMENT_PLAN.md)

## 方法

1. **提取历史事件。** [Detector v3](experiments/contextpollute_detector_v3_ablation/) 从对话结构、冻结模型的内部动态和语义表征中提取事件特征。拟合与校准使用干净轨迹，按 `seed_id` 分组。
2. **判断哪里异常。** [HistoFlow v4](experiments/contextpollute_histoflow_v4_ablation/) 的 Point 分支建模局部事件，Sequence 分支使用此前的事件序列。V10 将两路分数按干净校准集分别标准化，再等权平均。轨迹最高分用于判断是否存在异常，事件排序用于定位。
3. **调节历史影响。** [RoPE 虚拟老化](experiments/contextpollute_gt_rope_ablation/) 对选中位置的 Key 施加负向旋转 $K'_i=R(-\Delta w_i)K_i$，Value 保持不变。逆旋转可在精确算术下恢复该 Key。有限精度下的恢复误差和后续行为恢复需分别评估。

目前 v4 归档覆盖前两步。下方将定位结果、早期闭环行为和使用真实污染位置的干预实验分开列出。

## 实验结果

实验基于 [ContextPollute-Bench](https://github.com/WeAgentAI/ContextPollute)（[论文](https://arxiv.org/abs/2608.06057)）。验证集含 1,121 条 CALL/ANSWER、257 个 seed。OOD-600 含 600 条未见工具 CALL、328 个 seed，与验证集 seed 隔离。由于 OOD-600 已多次用于方法选择，后续将使用独立数据确认泛化能力。

### v4 定位 · 五模型宏平均

覆盖 Qwen3-1.7B、4B、8B、Hermes-3-8B 和 Llama-3.1-8B。下表摘自 [12 组完整结果](results/histoflow_v4_5model_leaderboard.txt)，数值均为百分比。

| 方案 | 事件 AUROC | 轨迹 AUROC | TPR@10 | Hit@1 | Hit@3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| V0 基础定位器 | 85.89 | 84.56 | 54.03 | 72.73 | 94.07 |
| V6 Point + Copula | 90.51 | 88.24 | 64.73 | 81.00 | 96.73 |
| V8 Causal Sequence | 91.44 | 89.24 | 62.33 | 77.93 | 95.93 |
| **V10 双路融合** | **93.42** | **91.43** | **74.23** | **85.63** | **98.27** |

Hit@k 衡量有污染标注的轨迹中，前 k 个事件是否命中至少一个污染事件。TPR@10 使用测试集干净轨迹最高分的第 90 百分位作为阈值。部署时实际误报率需用独立校准后固定的阈值另测。[指标实现](experiments/contextpollute_histoflow_v4_ablation/run_v4_ablation.py)

### v4 特征精简 · 三模型阶段结果

每格按 **36d / 71d** 排列。36d 保留 14 维结构、17 维模型动态与内部特征、5 维语义 PCA。模型名链接到各自的八组消融数据。

| 模型 | Hit@1 (%) | TPR@10 (%) | 评分时间 (ms/轨迹) | 评分加速比 |
| --- | ---: | ---: | ---: | ---: |
| [Qwen3-8B](results/histoflow_v4_dim_ablation_qwen8b/dim_ablation_ood600.json) | 86.83 / 85.67 | 82.17 / 80.00 | 130.37 / 395.29 | 3.03× |
| [Qwen3-4B](results/histoflow_v4_dim_ablation_qwen4b/dim_ablation_ood600.json) | 84.83 / 85.17 | 70.67 / 72.00 | 147.00 / 356.86 | 2.43× |
| [Hermes-3-8B](results/histoflow_v4_dim_ablation_hermes3_8b/dim_ablation_ood600.json) | 84.50 / 83.50 | 72.17 / 72.33 | 148.01 / 385.11 | 2.60× |

计时从读取好的 v3 特征开始，包含两个分支的批量评分与融合，按轨迹摊销。未计入 LLM 特征提取和生成。这里的 71d 为维度脚本中的 D8。它与上一表 V10 的特征排列有差异，跨脚本复现与多种子验证列入[实验计划](docs/EXPERIMENT_PLAN.md)。

### v2.2 闭环 · 工具调用行为

下表使用同一套 LU05 策略。CALL 需要决策、工具名和参数全部正确。胜/负分别表示相对 Vanilla 修复和破坏的样本数。每个视图各 600 条。

| 模型 | 污染准确率 Vanilla → LU05 | 干净准确率 Vanilla → LU05 | 干净胜/负 | 干净触发率 |
| --- | ---: | ---: | ---: | ---: |
| [Qwen3-8B](results/histoflow_v2_2_qwen8b/pvm_ood600.summary.txt) | 81.50% → 83.67% | 82.67% → 82.67% | 0 / 0 | 44.7% |
| [Qwen3-4B](results/histoflow_v2_2_qwen4b/pvm_ood600.summary.txt) | 77.83% → 79.50% | 84.33% → 84.83% | 3 / 0 | 46.0% |

Qwen3-8B 在干净视图上触发了 44.7%，未观察到原本正确的样本变错。触发率、实际误伤和净准确率需要分别报告。[v2.2 实现](experiments/contextpollute_histoflow_v2_2/)

## 快速复现

从仓库根目录执行。定位器汇总与合成数据测试使用 Python 3、NumPy 和 PyTorch，无需模型权重或 GPU。

```bash
git clone https://github.com/asdf12221/agents.git
cd agents

# 从现有 JSON 汇总结果，检查输出标题中的实际模型数
python experiments/contextpollute_histoflow_v4_ablation/run_v4_ablation.py --aggregate-root results
python experiments/contextpollute_histoflow_v4_dim_ablation/run_dim_ablation.py --aggregate-root results

# 在合成数据上检查维度消融流程
python experiments/contextpollute_histoflow_v4_dim_ablation/test_dim_ablation_cpu.py
```

<details>
<summary>使用真实特征重新训练定位器（以 Qwen3-8B 为例）</summary>

需要支持 CUDA 的 PyTorch 环境和本地 Detector v3 特征缓存。仓库中的汇总 JSON 无法替代缓存。以下命令以独立输出路径保存复跑结果。

```bash
python experiments/contextpollute_histoflow_v4_dim_ablation/run_dim_ablation.py \
  --feature-cache results/detector_v3_master_ablation_qwen8b/v3_features_cache_qwen8b.npz \
  --out-json runs/qwen8b/dim_seed42.json \
  --epochs 140 --n-steps 8 --seed 42
```

缺少缓存时，先按 [v3 启动脚本](experiments/contextpollute_detector_v3_ablation/run_master_ablation_one.sh) 准备本地模型、Transformers 环境及 `third_party/Contextpollute/data/` 下的 `val.jsonl` 和 `test_ood_600.jsonl`。脚本默认离线加载模型，运行前核对模型路径、`PYTHON`、`GPU_ID` 和输出目录，避免覆盖已归档结果。

</details>

## 历史实验

- **监督定位的收益与代价。** 早期 D3+D5 在 Qwen3-8B 污染视图上从 81.50% 提高到 84.33%，但在[干净视图审计](results/contextpollute_v11_clean_causal_qwen8b/ood600.summary.txt)中从 82.67% 降到 73.67%。这推动了后续的干净轨迹建模与选择性干预。
- **已知污染位置时的算子对照。** 对比原始 D5、Nyquist、Adaptive 及组合，分开报告 Wrong 和 Insufficient。[Qwen3-8B](results/gt_rope_ablation_qwen8b/gt_rope_ood600.summary.txt) · [Qwen3-4B](results/gt_rope_ablation_qwen4b/gt_rope_ood600.summary.txt) · [Hermes-3-8B](results/gt_rope_ablation_hermes3_8b/gt_rope_ood600.summary.txt)
- **RoPE 机制。** [位移与频带](results/contextpollute_v13_rope_mech_qwen8b/part1_exps1_6.summary.txt) · [距离与位置](results/contextpollute_v13_rope_mech_qwen8b/part2_exps7_10.summary.txt) · [等距对照](results/contextpollute_v13_rope_mech_qwen8b/part3_exps11_16.summary.txt) · [注意力质量匹配与恢复](results/contextpollute_v13_attn_audit_qwen8b/mass/report.txt)
- [早期五模型主表、配对区间与系统计时快照](https://github.com/asdf12221/agents/blob/3c8ff09e2432bd069ee7bb984695e9a4ddc1f978/README.md)。早期 D3/D5 的算子计时仅适用于其原始配置。

<details>
<summary>展开 V7–V13 代码和结果索引</summary>

| 模块 | 代码入口 | 已归档结果 |
| --- | --- | --- |
| **D3 定位器与 V9 五模型主实验** | [V7 D3](experiments/contextpollute_v7_elegant/) · [V9 主线](experiments/contextpollute_v9_d3_rope/) · [V9 汇总](experiments/contextpollute_v9_paper_compare/) | [主线审计](https://github.com/asdf12221/agents/tree/e3638ef06b65416883387ec18303d4b8f4c3ff8d/results/contextpollute_mainline_audit_20261212/) · [V9 对比表](results/paper_compare_table.md) |
| **外部对齐基线与 BFCL 迁移** | [V10 对齐与跨基准](experiments/contextpollute_v10_aligned_and_cross/) | [V10 Qwen8B](results/contextpollute_v10_aligned_qwen8b/) · [V10 BFCL](results/contextpollute_v10_bfcl_hard_qwen8b/) |
| **干净视图审计、Paged-KV 与 RAG** | [V11 机制与真实基准](experiments/contextpollute_v11_mechanistic_and_realworld/) | [V11 双视图](results/contextpollute_v11_clean_causal_qwen8b/) · [Paged-KV](results/contextpollute_v11_stress_pagedkv_qwen8b/) |
| **流式引擎、并发吞吐与 LongMemEval** | [V12 零泄漏流式套件](experiments/contextpollute_v12_fixed_zero_leak/) | [并发基准](results/contextpollute_v12_concurrent_qwen8b/) · [LongMemEval](https://github.com/asdf12221/agents/tree/e3638ef06b65416883387ec18303d4b8f4c3ff8d/results/contextpollute_v12_longmemeval_qwen8b/) |
| **RoPE 机理深度解剖** | [V13 16 项实验](experiments/contextpollute_v13_rope_mechanism/) · [AttentionInterface 5 项审计](experiments/contextpollute_rope_mechanism/) | [V13 Part 1–2](https://github.com/asdf12221/agents/tree/e3638ef06b65416883387ec18303d4b8f4c3ff8d/results/contextpollute_v13_rope_mech_qwen8b/) · [Attn 审计](https://github.com/asdf12221/agents/tree/e3638ef06b65416883387ec18303d4b8f4c3ff8d/results/contextpollute_v13_attn_audit_qwen8b/) |

</details>
