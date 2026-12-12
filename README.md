# ContextPollute · 多轮工具调用中的可逆上下文干预

**选工具时，怎样让模型少受旧调用干扰，填参数时又能读回需要的历史信息？**

我们用 **D3** 从一次前缀预填充（Prefill）得到的隐藏状态中定位可疑工具回合，再用 **D5** 旋转这些片段在 KV Cache 中的 Key，让模型把它们当作更早的历史。这个过程冻结大模型权重，保留历史 token 和 Value，无需重新计算整个前缀。

[问题](#1-问题) · [D3 定位](#2-d3-定位) · [D5 虚拟老化](#3-d5-虚拟老化) · [机制实验](#4-机制实验) · [准确率与效率](#5-准确率与效率) · [实验导航](#实验导航) · [复现](#复现)

> **当前结论**　静态 D3 + D5 在五个模型的污染 OOD-600 上均有提升。Qwen3-8B 在污染上下文中净多答对 17 题，却在干净上下文中净少答对 54 题。V15 和 V16 正在检验能否通过校准门控和分阶段恢复，同时保住选工具与填参数的准确率。

主表和机制结果来自 [2026-12-12 实验快照](https://github.com/asdf12221/agents/tree/6cef77586624415ccbee479b419156e7508320da/results)。[完整审计报告](https://github.com/asdf12221/agents/tree/6cef77586624415ccbee479b419156e7508320da/results/contextpollute_mainline_audit_20261212) · [66 组配对统计](https://github.com/asdf12221/agents/blob/6cef77586624415ccbee479b419156e7508320da/results/contextpollute_mainline_audit_20261212/paired.csv)

## 1. 问题

假设历史对话中有一条“取消订单 A 成功”的回执。用户现在说“帮我查询刚才那笔订单的退款进度”。模型需要从历史中取回订单号 A，却不能沿用上一次的取消操作。**同一个历史回合，对工具选择是干扰，对参数生成却是证据。**

| 方法 | 如何处理历史 | 代价或风险 |
| --- | --- | --- |
| 微调或策略蒸馏 | 通过训练改变模型使用历史的方式 | 需要更新模型权重，换模型时需要重新适配 |
| 删除后重新预填充 | 移除可疑回合，从新前缀计算缓存 | 删除的片段可能包含必要参数，长前缀重算耗时 |
| Delete-and-Shift | 删除缓存中的片段，重排后续 Key 的位置 | 被删信息需要另行保存才能恢复，剩余 token 的相对距离会变化 |
| D2 Log-Prior | 在注意力分数上加入负偏置 | 压制过强可能影响实体读取，本仓库的 4D 偏置实现还会增加解码开销 |

我们用 [ContextPollute-Bench](https://github.com/WeAgentAI/ContextPollute) 的原始历史（Original）和插入干扰后的历史（Polluted）做逐题对照，另保留可信状态参考（Oracle State）。[基准论文](https://arxiv.org/abs/2608.06057) · [固定 KV 基线](results/contextpollute-kv-baseline-20261207/)

## 2. D3 定位

模型完成历史前缀的 Prefill 时，探针缓存指定层的隐藏状态。随后用已有 KV 对最后一个提示 token 做一次查询。DecisionGate 判断当前请求是否需要调用工具，D3 的低秩双线性门控再结合查询与历史消息的特征，为候选消息打分。

推理时，将一次工具调用和对应回执合并成完整回合，取回合内最高分作为 $p_i$。只对通过门控且达到阈值的回合进行干预。训练的是轻量探针，底座模型保持冻结。[定位器训练](experiments/contextpollute_v7_elegant/fit_d3_listwise_gate.py) · [推理与片段选择](experiments/contextpollute_v9_d3_rope/d3_rope_unified.py)

| OOD-600 污染消息定位 | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| [Qwen3-1.7B](results/contextpollute_v7_elegant_qwen1.7b/d3_listwise_gate.summary.json) | 94.01% | 98.13% | **96.03%** |
| [Qwen3-4B](results/contextpollute_v7_elegant_qwen4b/d3_listwise_gate.summary.json) | 93.39% | 97.36% | **95.33%** |
| [Qwen3-8B](results/contextpollute_v7_elegant_qwen8b/d3_listwise_gate.summary.json) | 93.94% | 97.94% | **95.90%** |
| [Hermes-3-8B](results/contextpollute_v7_elegant_hermes3_8b/d3_listwise_gate.summary.json) | 91.02% | 96.65% | **93.75%** |
| [Llama-3.1-8B](results/contextpollute_v7_elegant_llama31_8b/d3_listwise_gate.summary.json) | 90.38% | 98.65% | **94.33%** |

定位结果回答了“有污染时能否找对消息”。干净对话还要求模型判断“这里有没有污染”。Qwen3-8B 的旧门控在 600 条原始历史中触发了 576 次，触发率为 **96%**。V15 的 D3-v2 因此增加了对话级污染存在性判断。

## 3. D5 虚拟老化

### 对缓存 Key 施加负向位移

对选中回合 $i$ 内的每个 token，在参与干预的层上按门控分数旋转已编码位置的 Key。下式中的 $R$ 使用模型自身的 RoPE 频率。

$$
\Delta_i = -4096\,p_i, \qquad K'_{i,t} = R(\Delta_i)K_{i,t}, \qquad V'_{i,t} = V_{i,t}.
$$

例如 $p_i=0.5$ 时，位移是 −2048。序列长度和其他 token 的位置保持不变。保留位移量即可施加反向旋转，无需为逆变换另存一整份历史 KV。

$$
R(-\Delta_i)\,R(\Delta_i)K_{i,t}=K_{i,t}.
$$

这个恒等式描述精确算术下的历史 Key。实际计算存在浮点舍入，而且在干预期间新生成的工具名 token 已写入自己的 KV。旋回历史 Key 无法撤销这些新状态，这正是短前缀重放要检验的问题。

### 为什么要在工具名与参数之间切换

在 [V11 的 Qwen3-8B 双视图实验](results/contextpollute_v11_clean_causal_qwen8b/ood600.summary.txt)中，静态 D5 在整段生成期间保持开启。

| 同一批 600 题 | 无干预 | D3 + D5 | 错 → 对 | 对 → 错 | 净变化 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 污染上下文 | 489/600 | 506/600 | 27 | 10 | **+2.83 pp** |
| 原始上下文 | 496/600 | 442/600 | 4 | 58 | **−9.00 pp** |

干净上下文中由对变错的 58 题里，**39 题仍选对了工具，但参数不再完全匹配**。这占全部退化案例的 67.2%。因此我们分别检查工具名和参数，并保留完整调用正确率作为最终指标。[逐题判分](results/contextpollute_v11_clean_causal_qwen8b/ood600.jsonl)

| 实验方案 | 干预何时生效 | 要验证的问题 |
| --- | --- | --- |
| [V15 分阶段恢复](https://github.com/asdf12221/agents/tree/6cef77586624415ccbee479b419156e7508320da/experiments/contextpollute_v15_clean_gate_and_phase_rope) | 选工具时开启 D5，进入参数区时完全、部分或自适应恢复 | 恢复历史访问能否减少参数错误？ |
| [V16 P1 决策分叉点](https://github.com/asdf12221/agents/blob/6cef77586624415ccbee479b419156e7508320da/experiments/contextpollute_v16_surgical_rope_suite/run_p1_decision_point_rope.py) | 只在候选工具名的 token 路径分叉时开启 | 只干预 1–3 个关键 token 是否足够？ |
| [V16 P2 反事实前缀重放](https://github.com/asdf12221/agents/blob/6cef77586624415ccbee479b419156e7508320da/experiments/contextpollute_v16_surgical_rope_suite/run_p2_counterfactual_prefix_replay.py) | 选定工具名后，基于原始历史 KV 重放刚生成的短前缀，再填写参数 | 新生成的 KV 是否会延续干预影响？ |
| [V16 P6 注意力头路由](https://github.com/asdf12221/agents/blob/6cef77586624415ccbee479b419156e7508320da/experiments/contextpollute_v16_surgical_rope_suite/run_p6_head_routing.py) | 按验证集估计的头功能分配旋转强度 | 能否保护复制实体信息的注意力头？ |
| [V16 P7 最小必要位移](https://github.com/asdf12221/agents/blob/6cef77586624415ccbee479b419156e7508320da/experiments/contextpollute_v16_surgical_rope_suite/run_p7_min_intervention_rope.py) | 对每个样本搜索满足目标的较小位移 | 固定 −4096 是否会过度干预？ |

以上是待验证方案。验收同时报告污染视图增益、干净视图损失、门控触发率和参数错误，单独记录短前缀重放的成本。

## 4. 机制实验

### 位移方向与频段

[V13 Part 1](https://github.com/asdf12221/agents/blob/6cef77586624415ccbee479b419156e7508320da/results/contextpollute_v13_rope_mech_qwen8b/part1_exps1_6.summary.txt) 在 Qwen3-8B 的 120 题上比较同一批缓存。下表的注意力质量是分配给 D3 选中区域的注意力权重之和，再按实验定义取平均。

| 条件 | 选中区域注意力质量 | 完整调用正确率 |
| --- | ---: | ---: |
| 无干预 | 5.65% | 70.00% |
| 仅高频 −4096 | 5.65% | 69.17% |
| 仅中频 −4096 | 6.24% | 69.17% |
| 仅低频 −4096 | 3.88% | 69.17% |
| 全频 −4096 | 3.27% | 70.00% |
| 全频 +4096 | 30.86% | 8.33% |
| 随机相位旋转 | 18.19% | 33.33% |

仅旋转低频就复现了全频负向位移约 74% 的注意力降幅，但这批题的正确率没有随之上升。正向位移则让选中区域获得更多注意力。Exp 8 测得 +4096 时该区域增加 25.21 个百分点，序列开头和最近上下文分别减少 16.26 和 6.02 个百分点。这个方向的变化与工具调用正确率大幅下降同时出现。

[Part 2](https://github.com/asdf12221/agents/blob/6cef77586624415ccbee479b419156e7508320da/results/contextpollute_v13_rope_mech_qwen8b/part2_exps7_10.summary.txt) 进一步比较了虚拟位移和实际插入填充文本。在长度 4096 时，两者分别答对 84/120 和 83/120。分数接近，尚未做等效性检验。负向位移从 −32768 增至 −65536 时，选中区域的注意力质量从 2.31% 回升至 4.19%，说明位移绝对值更大也可能削弱抑制效果。

### 注意力质量能解释多少收益

独立的 [AttentionInterface 配对审计](https://github.com/asdf12221/agents/tree/6cef77586624415ccbee479b419156e7508320da/results/contextpollute_v13_attn_audit_qwen8b/mass) 使用 200 题，测量预测工具名首个 token 时的注意力。其测量位置和样本范围与上表不同。

| 干预 | 选中区域注意力质量 | 工具名正确率 | 完整调用正确率 |
| --- | ---: | ---: | ---: |
| 无干预 | 9.17% | 78.00% | 67.50% |
| D2 Log-Prior | 0.86% | 80.50% | 64.50% |
| D5 −4096 | 4.17% | 83.00% | 70.50% |
| Match Mass · 只匹配 D5 的区域总质量 | 4.16% | 83.00% | 70.00% |
| Restore Mass · 保留旋转并恢复原区域总质量 | 9.46% | 78.50% | 67.00% |

匹配注意力质量后，工具名指标复现了 D5 的提升。恢复原质量后，收益接近消失。D5 的工具名正确率上升 **5.00 pp**，完整调用正确率上升 **3.00 pp**，后者的 [95% 区间](https://github.com/asdf12221/agents/blob/6cef77586624415ccbee479b419156e7508320da/results/contextpollute_v13_attn_audit_qwen8b/mass/paired.csv) 为 [−2.12, +8.17] pp。证据支持注意力质量参与这一机制，仍不足以认定它是唯一原因。

<details>
<summary>如何理解 Clean-KL 和缺测项</summary>

固定查询并在未选中的干净 token 内重新归一化后，D5 −4096 在 Part 1 和 Part 2 的 Clean-KL 都显示为 0.000000。Delete-and-Shift 分别为 0.284645 和 0.433178。这个量只描述子集内部的注意力分布，不能证明完整生成过程无损。Part 2 的删除操作缩短了缓存，旧实现未重新映射 sink、clean、recent 三个区域，其新质量和变化量保留为 `null`。

</details>

## 5. 准确率与效率

### 五模型主结果

每行对比同一模型在同一组**污染上下文**中的表现。OOD-600 只含工具调用题，决策、工具名和参数全部正确才计分。验证集含 846 条 CALL 和 275 条 ANSWER，BehMac 是两类正确率的等权平均，ANSWER 只评价是否选择作答。

| 模型 | OOD 无干预 | OOD D3 + D5 | 增益及 95% 区间（百分点） | 验证集 BehMac 前 → 后 |
| --- | ---: | ---: | ---: | ---: |
| [Qwen3-1.7B](results/contextpollute_v9_d3_rope_qwen1.7b/) | 62.83% | **71.50%** | +8.67 [5.53, 11.88] | 48.14% → 55.58% |
| [Qwen3-4B](results/contextpollute_v9_d3_rope_qwen4b/) | 77.83% | **83.67%** | +5.83 [3.58, 8.25] | 80.90% → 84.01% |
| [Qwen3-8B](results/contextpollute_v9_d3_rope_qwen8b/) | 81.50% | **84.33%** | +2.83 [0.83, 4.93] | 68.66% → 70.66% |
| [Hermes-3-8B](results/contextpollute_v9_d3_rope_hermes3_8b/) | 53.83% | **67.00%** | +13.17 [9.46, 16.89] | 59.35% → 62.49% |
| [Llama-3.1-8B](results/contextpollute_v9_d3_rope_llama31_8b/) | 7.83% | **20.00%** | +12.17 [8.53, 15.86] | 12.51% → 18.06% |

验证集按 `seed_id` 做五折折外评估。验证集的 257 个 seed 与 OOD 的 328 个 seed 没有交集。表中差值由未舍入分数计算，区间按 seed 整组配对重采样 10,000 次，未做多重比较校正。[66 组配对统计](https://github.com/asdf12221/agents/blob/6cef77586624415ccbee479b419156e7508320da/results/contextpollute_mainline_audit_20261212/paired.csv) · [历史 V10 分片 ID 映射](https://github.com/asdf12221/agents/blob/6cef77586624415ccbee479b419156e7508320da/results/contextpollute_mainline_audit_20261212/v10_index.csv)

### 与其他方法和迁移任务的对照

- **跨架构差异**　V10 对齐评估中，D5 在 Qwen3-4B、Qwen3-8B 和 Hermes-3-8B 得分最高。[Llama-3.1-8B](results/contextpollute_v10_aligned_llama31_8b/ood600_v10_aligned.summary.txt) 上 D5 为 20.00%，落后于 PASTA 的 31.67%。
- **论文参照**　[原论文对照表](results/paper_compare_table.md) 收录的 Qwen3-8B Oracle-OPD（O-SFT 教师）为 82.17%，本仓库 D3 + D5 为 84.33%。两组基线和实验配置不同，2.16 pp 的数值差距仅作跨实验参考。
- **BFCL**　[迁移实验](results/contextpollute_v10_bfcl_hard_qwen4b/bfcl_v10.summary.txt) 的 400 题只核对首个预测工具名。Qwen3-4B、Qwen3-8B、Llama-3.1-8B 分别变化 −0.25、+0.25、−0.75 pp。Hermes 仅有 83 题，未纳入完整比较。
- **LongMemEval**　78 道知识更新题按当前答案子串命中计分。[Qwen3-4B](https://github.com/asdf12221/agents/tree/6cef77586624415ccbee479b419156e7508320da/results/contextpollute_v12_longmemeval_qwen4b) 从 47 题提升至 48 题，[Qwen3-8B](https://github.com/asdf12221/agents/tree/6cef77586624415ccbee479b419156e7508320da/results/contextpollute_v12_longmemeval_qwen8b) 仍为 49 题。由于缺少旧答案标签，第二轮与两轮全对率均不计分。

### 缓存操作和端到端延迟

两组微基准使用合成 token 序列和固定的 32 步解码。表中的加速比等于重新预填充并解码的耗时除以复用缓存、执行 D5 并解码的耗时。D5 操作一列仅计旋转本身。

| 模型与实验 | 批量 | 上下文长度 | D5 操作 | D5 总耗时 | 重算总耗时 | 加速比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Qwen3-4B · 长上下文](results/contextpollute_v11_stress_pagedkv_qwen4b/stress_pagedkv.summary.txt) | 1 | 16,384 | 4.99 ms | 811.3 ms | 2,101.6 ms | **2.59×** |
| [Qwen3-8B · 长上下文](results/contextpollute_v11_stress_pagedkv_qwen8b/stress_pagedkv.summary.txt) | 1 | 16,384 | 4.52 ms | 896.8 ms | 2,783.5 ms | **3.10×** |
| [Qwen3-4B · 批处理](results/contextpollute_v12_concurrent_qwen4b/concurrent.summary.txt) | 4 | 8,192 | 6.81 ms | 980.7 ms | 3,110.3 ms | **3.17×** |
| [Qwen3-8B · 批处理](results/contextpollute_v12_concurrent_qwen8b/concurrent.summary.txt) | 8 | 2,048 | 4.48 ms | 953.7 ms | 2,538.0 ms | **2.66×** |

在 4B、批量 4、长度 8,192 的配置下，Delete-and-Shift 的缓存操作耗时 40.67 ms，约为 D5 的 6 倍。计入解码后，Delete-and-Shift 总耗时 929.2 ms，反而比 D5 少 51.5 ms。**算子加速与端到端加速要分开比较。**

以上计时针对给定片段的缓存干预和解码，未单独核算 D3 定位成本。D5 可沿用常规注意力接口。实际采用的融合内核、分页缓存碎片率和峰值并发容量还需在目标推理引擎上测量。

## 实验导航

[默认分支](https://github.com/asdf12221/agents/tree/main) 收录历史基线和实验入口。[实验分支](https://github.com/asdf12221/agents/tree/exp/runtime-steering) 还包含复评脚本、机制实验产物和后续套件。上面的跨分支结果链接固定在 [2026-12-12 审计快照](https://github.com/asdf12221/agents/tree/6cef77586624415ccbee479b419156e7508320da/results)，便于复核表中数字。

| 方向 | 代码入口 |
| --- | --- |
| 定位与校准 | [V3 双门控](experiments/contextpollute_dual_gate_v3/) · [V4 校准](experiments/contextpollute_v4_methods/) · [V7 D3 定位器](experiments/contextpollute_v7_elegant/) |
| KV 干预与污染传播 | [V5 衰减](experiments/contextpollute_v5_winners/) · [因果后缀审计](experiments/contextpollute_causal_suffix/) · [V9 D3 + RoPE](experiments/contextpollute_v9_d3_rope/) |
| 基线、干净视图与迁移 | [V9 五模型比较](experiments/contextpollute_v9_paper_compare/) · [V10 外部对照](experiments/contextpollute_v10_aligned_and_cross/) · [V11 双视图](experiments/contextpollute_v11_mechanistic_and_realworld/) · [V12 修复版](experiments/contextpollute_v12_fixed_zero_leak/) |
| RoPE 机制 | [V13 16 项实验](experiments/contextpollute_v13_rope_mechanism/) · [AttentionInterface 5 项配对审计](experiments/contextpollute_rope_mechanism/) |
| 后续实验代码 | [V15 干净视图校准与分阶段干预](https://github.com/asdf12221/agents/tree/6cef77586624415ccbee479b419156e7508320da/experiments/contextpollute_v15_clean_gate_and_phase_rope) · [V16 选择性 RoPE](https://github.com/asdf12221/agents/tree/6cef77586624415ccbee479b419156e7508320da/experiments/contextpollute_v16_surgical_rope_suite) |

## 复现

### 从归档输出复算主表

需要 Python 和 NumPy。以下命令检出审计快照，在 CPU 上重建 66 组配对统计和 V10 ID 映射，无需模型或原始对话数据。

```bash
git clone -b exp/runtime-steering https://github.com/asdf12221/agents.git
cd agents
git switch --detach 6cef77586624415ccbee479b419156e7508320da
python -m pip install numpy
python scripts/audit_mainline.py
```

输出位于 `results/contextpollute_mainline_audit_20261212/`。如需从原始生成文本重新判分，请查看[评测器与数据要求](https://github.com/asdf12221/agents/tree/6cef77586624415ccbee479b419156e7508320da/results/contextpollute_mainline_audit_20261212)。仅查看旧版论文对照表时，可用 Python 标准库运行以下命令。旧表的验证集区间按微平均计算，宏平均比较请使用上面的审计结果。

```bash
python experiments/contextpollute_v9_paper_compare/summarize_paper_compare.py --results-dir results --out-md runs/paper_compare.md
```

<details>
<summary><strong>在 CPU 上检查 RoPE 位移和注意力实现</strong></summary>

使用 Python 3.11 或 3.12，先安装适配本机的 PyTorch。测试使用随机初始化的小型 Qwen3 和 Llama，无需下载模型权重。

```bash
python -m pip install -r experiments/contextpollute_rope_mechanism/requirements.txt
python experiments/contextpollute_rope_mechanism/test_physics.py
```

</details>

<details>
<summary><strong>使用本地 Qwen3-8B 在 GPU 上试跑</strong></summary>

准备 Bash、CUDA 版 PyTorch、Accelerate 和上面的依赖。将模型路径替换为本地权重与分词器所在的目录。上游数据目录须包含 `data/val.jsonl`、`data/test_ood_600.jsonl` 和 `training/eval/lib_pollute_metrics.py`。

```bash
git clone https://github.com/WeAgentAI/ContextPollute.git third_party/Contextpollute
export PYTHON=python
export REPO_ROOT=third_party/Contextpollute
export QWEN8B_MODEL=/path/to/Qwen3-8B
export GPU_IDS=0

# 已有 V4 和 D3 权重时跳过拟合
bash experiments/contextpollute_v9_paper_compare/launch_v9_paper_compare_4gpu.sh qwen8b_fit

# 只跑 8 题，检查 V13 的第 1、2、3、5、6 项
MAX_SAMPLES=8 bash experiments/contextpollute_v13_rope_mechanism/launch_v13_rope_mechanism_4gpu.sh fast_core_qwen8b

# 独立运行 AttentionInterface 五项小样本审计
CUDA_VISIBLE_DEVICES=0 MODEL="$QWEN8B_MODEL" CP="$REPO_ROOT" bash experiments/contextpollute_rope_mechanism/run_all.sh pilot
```

拟合产生的 `results/contextpollute_v4_qwen8b/v4_method_bundle.pt` 和 `results/contextpollute_v7_elegant_qwen8b/d3_listwise_gate.pt` 不随 Git 分发。V13 分片与汇总写入 `results/contextpollute_v13_rope_mech_qwen8b/`，独立审计默认写入该实验代码目录的 `runs/`。

</details>
