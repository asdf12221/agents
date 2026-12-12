# ContextPollute · 多轮工具调用中的可逆注意力路由

**冻结基座模型，复用历史 KV Cache，在工具选择与参数生成之间动态调整对历史的访问。**

[研究命题](#研究命题与核心贡献) · [问题建模](#一问题建模) · [两阶段方法](#二两阶段方法) · [机理验证](#三机理验证) · [主实验与系统效率](#四主实验与系统效率) · [实验导航](#实验导航) · [复现](#复现)

## 研究命题与核心贡献

同一条历史回执可能同时包含误导当前决策的工具名和必须复用的订单号。本文研究一个推理期控制问题：**模型能否在选择工具时降低对旧调用的依赖，再在生成参数时恢复对同一段历史的访问？**

我们将历史污染处理分成定位与干预两个阶段。D3 从一次历史前缀预填充中提取特征，定位可能干扰当前请求的工具回合。D5 对这些回合的缓存 Key 施加负向 RoPE 旋转，在不改变历史 Value、序列长度和 token 顺序的条件下调整注意力。V15/V16 进一步研究何时开启、减弱和撤销这一干预。

| 贡献 | 核心证据与适用范围 |
| --- | --- |
| **定位与干预解耦** | 在 OOD-600 上，五个模型的污染消息定位 F1 为 93.75%–96.03%。静态 D3 + D5 相对各自无干预基线提升 2.83–13.17 个百分点。 |
| **可逆的键空间干预** | 利用旋转的等距性与可逆性保留历史信息。Qwen3-8B 在 16,384 token 合成微基准中，相对重新预填充加速 3.10×。 |
| **干预机制与边界** | 频段消融、方向反转和注意力质量匹配实验共同检验负向位移的作用。干净视图上的参数错误揭示了全程开启 D5 的代价，推动了分阶段恢复与短前缀重放实验。 |

主表和机制结果来自 [2026-12-12 实验快照](https://github.com/asdf12221/agents/tree/6cef77586624415ccbee479b419156e7508320da/results)。[完整审计报告](https://github.com/asdf12221/agents/tree/6cef77586624415ccbee479b419156e7508320da/results/contextpollute_mainline_audit_20261212) · [66 组配对统计](https://github.com/asdf12221/agents/blob/6cef77586624415ccbee479b419156e7508320da/results/contextpollute_mainline_audit_20261212/paired.csv)

## 一、问题建模

给定多轮前缀 $X=(x_1,\ldots,x_L)$ 和当前请求 $q$，模型先选择工具 $u$，再生成参数 $a$。完整调用的条件概率可分解为

$$
P_\theta(u,a\mid X,q)=P_\theta(u\mid X,q)\,P_\theta(a\mid u,X,q).
$$

历史中干扰当前决策的片段记作 $S_{\mathrm{poll}}$。例如，用户刚取消订单 A，现在询问退款进度。之前的取消操作可能诱使模型重复调用错误的工具，但回执里的订单号 A 仍是查询退款所需的参数。**片段的用途取决于生成阶段。** 因此，评价干预时需要同时观察工具名、参数和完整调用，并检查没有注入干扰的原始历史。

| 方法 | 如何处理历史 | 代价或风险 |
| --- | --- | --- |
| 微调或策略蒸馏 | 通过训练改变模型使用历史的方式 | 需要更新模型权重，换模型时需要重新适配 |
| 删除后重新预填充 | 移除可疑回合，从新前缀计算缓存 | 删除的片段可能包含必要参数，长前缀重算耗时 |
| Delete-and-Shift | 删除缓存中的片段，重排后续 Key 的位置 | 被删信息需要另行保存才能恢复，剩余 token 的相对距离会变化 |
| D2 Log-Prior | 在注意力分数上加入负偏置 | 压制过强可能影响实体读取，本仓库的 4D 偏置实现还会增加解码开销 |

我们用 [ContextPollute-Bench](https://github.com/WeAgentAI/ContextPollute) 的原始历史（Original）和插入干扰后的历史（Polluted）做逐题对照，另保留可信状态参考（Oracle State）。[基准论文](https://arxiv.org/abs/2608.06057) · [固定 KV 基线](results/contextpollute-kv-baseline-20261207/)

## 二、两阶段方法

### 2.1 单次前缀预填充与低秩双线性定位

在深层 pre-MLP 表征上挂载轻量探针。历史前缀只预填充一次，随后复用 KV 对提示末尾 token 做一次查询。DecisionGate 判断是否需要调用工具。D3 的 ReceiptGate 在同一对话内对候选消息表征做组中心化，用秩为 64 的投影计算查询与消息间的匹配分数。训练只更新探针参数。

设 $z_m$ 为候选消息的 logit，$\mathcal P$ 与 $\mathcal N$ 分别为同一对话中的污染和干净候选集合。训练目标在二元交叉熵上加入成对间隔损失。

$$
\mathcal L_{\mathrm{D3}}=\mathcal L_{\mathrm{BCE}}+
0.5\,\mathbb E_{i\in\mathcal P,\,j\in\mathcal N}
\left[\max(0,1-z_i+z_j)\right].
$$

只有一类候选时，训练仅计算交叉熵。推理时将工具调用与回执合并为回合 $i$，取其中最高的消息分数 $p_i=\max_{m\in i}\sigma(z_m)$ 作为干预强度依据。下表按**候选消息**统计 F1，完整工具调用的正确率见第四节。[探针训练](experiments/contextpollute_v7_elegant/fit_d3_listwise_gate.py) · [回合聚合与选择](experiments/contextpollute_v9_d3_rope/d3_rope_unified.py)

| OOD-600 污染消息定位 | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| [Qwen3-1.7B](results/contextpollute_v7_elegant_qwen1.7b/d3_listwise_gate.summary.json) | 94.01% | 98.13% | **96.03%** |
| [Qwen3-4B](results/contextpollute_v7_elegant_qwen4b/d3_listwise_gate.summary.json) | 93.39% | 97.36% | **95.33%** |
| [Qwen3-8B](results/contextpollute_v7_elegant_qwen8b/d3_listwise_gate.summary.json) | 93.94% | 97.94% | **95.90%** |
| [Hermes-3-8B](results/contextpollute_v7_elegant_hermes3_8b/d3_listwise_gate.summary.json) | 91.02% | 96.65% | **93.75%** |
| [Llama-3.1-8B](results/contextpollute_v7_elegant_llama31_8b/d3_listwise_gate.summary.json) | 90.38% | 98.65% | **94.33%** |

**D3-v2 的校准目标。** 在已知存在污染的对话里找到可疑消息，与在完整对话层面判定是否应当干预，是两个不同的任务。旧 D3 在 Qwen3-8B 的 600 条干净历史中触发 576 次。V15 增加对话级污染存在性门控，以降低误触发，同时检验污染视图的原有增益能否保留。

### 2.2 键空间等距旋转与动态可逆控制

对选中回合 $i$ 中位置 $j$ 的历史 Key，在参与干预的层上使用模型原有 RoPE 频率施加额外旋转。令 $\Delta=4096$，$g(t)\in[0,1]$ 为解码步 $t$ 的阶段控制系数。

$$
K_{i,j}^{(t)}=R\!\left(-\Delta p_i g(t)\right)K_{i,j},
\qquad V_{i,j}^{(t)}=V_{i,j}.
$$

静态 D5 令 $g(t)=1$。例如 $p_i=0.5$ 对应 −2048 的虚拟位移。阶段切换时只需应用两次目标位移之差，避免每一步重复累积旋转。对任意角位移 $\delta$，正交旋转满足

$$
\lVert R(\delta)K\rVert_2=\lVert K\rVert_2,\qquad
R(-\delta)R(\delta)K=K.
$$

因此，静态干预和原地恢复可以保留历史 KV 的形状与排列，逆变换只需记录位移，不要求复制整份历史缓存。这里的 **Zero Re-Prefill** 指无需重新计算整个历史前缀。精确算术下的可逆性仅适用于被旋转的 Key，实际计算有浮点误差，干预期间新生成的 token 也可能保留早期决策的影响。

### 2.3 从全程干预到按需恢复

在 [V11 的 Qwen3-8B 双视图实验](results/contextpollute_v11_clean_causal_qwen8b/ood600.summary.txt)中，静态 D5 在整段生成期间保持开启。

| 同一批 600 题 | 无干预 | D3 + D5 | 错 → 对 | 对 → 错 | 净变化 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 污染上下文 | 489/600 | 506/600 | 27 | 10 | **+2.83 pp** |
| 原始上下文 | 496/600 | 442/600 | 4 | 58 | **−9.00 pp** |

在原始历史上，静态干预使完整调用正确率从 82.67% 降至 73.67%。在各自工具名正确的样本中，参数完全匹配率从 91.68% 降至 84.19%（−7.49 pp）。进一步逐题配对，**58 个由对变错的案例中有 39 个仍选对了工具，错误出在参数**。这一观察给出了分阶段控制要解决的具体问题。[逐题判分](results/contextpollute_v11_clean_causal_qwen8b/ood600.jsonl) · [条件参数正确率](https://github.com/asdf12221/agents/blob/6cef77586624415ccbee479b419156e7508320da/results/contextpollute_v15_round1_alignment/alignment.json)

| 实验方案 | 干预何时生效 | 要验证的问题 |
| --- | --- | --- |
| [V15 分阶段恢复](https://github.com/asdf12221/agents/tree/6cef77586624415ccbee479b419156e7508320da/experiments/contextpollute_v15_clean_gate_and_phase_rope) | 选工具时开启 D5，进入参数区时完全、部分或自适应恢复 | 恢复历史访问能否减少参数错误？ |
| [V16 P1 决策分叉点](https://github.com/asdf12221/agents/blob/6cef77586624415ccbee479b419156e7508320da/experiments/contextpollute_v16_surgical_rope_suite/run_p1_decision_point_rope.py) | 用 Token Trie 跟踪合法后继集合，仅在 $\lvert\mathcal C_t\rvert>1$ 时开启 | 只干预 1–3 个关键 token 是否足够？ |
| [V16 P2 反事实前缀重放](https://github.com/asdf12221/agents/blob/6cef77586624415ccbee479b419156e7508320da/experiments/contextpollute_v16_surgical_rope_suite/run_p2_counterfactual_prefix_replay.py) | 丢弃干预期间新增的短前缀 KV，在原始历史上以 teacher forcing 重放已选工具名，再填写参数 | 新生成的 KV 是否会延续干预影响？ |
| [V16 P6 注意力头路由](https://github.com/asdf12221/agents/blob/6cef77586624415ccbee479b419156e7508320da/experiments/contextpollute_v16_surgical_rope_suite/run_p6_head_routing.py) | 按验证集估计的头功能分配旋转强度 | 能否保护复制实体信息的注意力头？ |
| [V16 P7 最小必要位移](https://github.com/asdf12221/agents/blob/6cef77586624415ccbee479b419156e7508320da/experiments/contextpollute_v16_surgical_rope_suite/run_p7_min_intervention_rope.py) | 对每个样本搜索满足目标的较小位移 | 固定 −4096 是否会过度干预？ |

P1 检验决策对干预的敏感性是否集中在少数分叉步。P2 保持已选工具名不变，比较原地恢复与短前缀重放，检验新写入的 KV 是否继续影响参数。两者均以干净和污染视图的配对结果验收。

## 三、机理验证

RoPE 在不同频率上旋转查询与键，二者的内积没有随距离单调下降的数学保证。我们在 Qwen3-8B 上分开检验三个问题：位移方向为何重要，哪些频段贡献了变化，以及注意力质量的变化能在多大程度上解释工具选择。

### 3.1 方向不对称与近因偏好

[V13 Part 1](https://github.com/asdf12221/agents/blob/6cef77586624415ccbee479b419156e7508320da/results/contextpollute_v13_rope_mech_qwen8b/part1_exps1_6.summary.txt) 在相同的 120 条样本上固定查询，比较 D3 选中区域的平均 logit $s_{\mathrm{poll}}$ 与注意力权重之和 $A_{\mathrm{poll}}$。准确率另由实际解码得到。

| 位移系数 | 平均 logit | 区域注意力质量 | 完整调用正确率 |
| ---: | ---: | ---: | ---: |
| 0 | +1.834 | 0.0565 | 70.00% |
| −1024 | +0.916 | 0.0369 | 未测 |
| −4096 | +0.233 | 0.0327 | 70.00% |
| −8192 | −0.320 | 0.0308 | 未测 |
| +4096 | +4.462 | 0.3086 | 8.33% |

**负向位移的有效范围。** 在这些负向采样点上，两项注意力指标随位移幅度增加而下降。扩大扫描范围后，区域质量在 −32768 降至 0.0231，在 −65536 回升至 0.0419。另一个整体平移前缀的对照实验在未选中区域测得，0 到 −4096 的平均 logit 每千 token 下降 0.178。这个局部斜率 $\kappa$ 不应外推到任意距离。

**正向位移的代价。** +4096 将历史 Key 的虚拟位置向查询推进，部分位置可能越过查询。Exp 8 中，选中区域增加 25.21 个百分点的注意力质量，序列开头与最近上下文分别减少 16.26 和 6.02 个百分点。单独的边界实验把该区域推到查询之后 4096 个位置时，120 题中有 14 题被归为重复或退化输出。虚拟位移改变了位置相位，未放开对真实未来 token 的因果掩码。

### 3.2 频段消融与物理距离对照

在 −4096 的三频段消融中，仅旋转高频、中频、低频时，选中区域的注意力质量分别为 **0.0565、0.0624、0.0388**。低频单独复现了全频旋转约 74% 的降幅，但三组完整调用正确率均为 69.17%。等距随机相位旋转使区域质量升至 0.1819，正确率降至 33.33%。这些结果支持低频相位对抑制作用有重要贡献，不能单凭频段消融确定这种偏好在预训练中如何形成。

[Part 2](https://github.com/asdf12221/agents/blob/6cef77586624415ccbee479b419156e7508320da/results/contextpollute_v13_rope_mech_qwen8b/part2_exps7_10.summary.txt) 比较了负向虚拟位移和实际插入填充文本。两条曲线在测试范围内方向一致，正确率差异随长度变化。

| 目标长度 | 虚拟位移的区域质量 | 物理填充的区域质量 | 虚拟位移正确率 | 物理填充正确率 |
| ---: | ---: | ---: | ---: | ---: |
| 256 | 0.0456 | 0.0474 | 70.00% | 69.17% |
| 1024 | 0.0369 | 0.0415 | 68.33% | 69.17% |
| 2048 | 0.0335 | 0.0378 | 67.50% | 70.83% |
| 4096 | 0.0327 | 0.0365 | 70.00% | 69.17% |

两种操作在 4096 时只相差一题。物理填充还会改变输入内容和后续隐状态，当前实验尚未建立统计等效性。

### 3.3 注意力质量的中介作用

独立的 [AttentionInterface 审计](https://github.com/asdf12221/agents/tree/6cef77586624415ccbee479b419156e7508320da/results/contextpollute_v13_attn_audit_qwen8b/mass) 在 200 题上测量预测工具名首个 token 时的注意力。**Match Mass** 不旋转 Key，只调整选中区域的总质量以匹配 D5。**Restore Mass** 保留旋转，在给定查询和注意力头上将区域质量调回未旋转的目标值。两组局部匹配的最大绝对误差均为 $1.25\times10^{-6}$。不同干预会影响后续查询，因此跨层、跨样本汇总的均值仍可不同。

| 干预 | 区域质量 | 工具名正确率 | 参数完全匹配率 | 完整调用正确率 |
| --- | ---: | ---: | ---: | ---: |
| 无干预 | 0.0917 | 78.00% | 75.50% | 67.50% |
| D2 Log-Prior | 0.0086 | 80.50% | 73.50% | 64.50% |
| D5 −4096 | 0.0417 | 83.00% | 77.50% | 70.50% |
| Match Mass | 0.0416 | 83.00% | 77.00% | 70.00% |
| Restore Mass | 0.0946 | 78.50% | 75.00% | 67.00% |

匹配区域质量复现了 D5 的工具名增益，恢复质量后增益接近消失。D2 把质量降至原值约十分之一，工具名正确率提高，参数匹配率却下降。上表的参数指标以全部 200 题为分母，与第 2.3 节的条件匹配率不同。

D5 相对无干预的工具名增益为 **+5.00 pp**，95% 区间为 [+0.93, +9.62] pp。完整调用增益为 **+3.00 pp**，区间为 [−2.12, +8.17] pp。该结果支持注意力质量是作用路径之一，对最终行为的效应量仍有不确定性。[逐项配对统计](https://github.com/asdf12221/agents/blob/6cef77586624415ccbee479b419156e7508320da/results/contextpollute_v13_attn_audit_qwen8b/mass/paired.csv)

<details>
<summary>如何理解 Clean-KL 和缺测项</summary>

固定查询并在未选中的干净 token 内重新归一化后，D5 −4096 在 Part 1 和 Part 2 的 Clean-KL 都显示为 0.000000。Delete-and-Shift 分别为 0.284645 和 0.433178。这个量只描述子集内部的注意力分布，不能证明完整生成过程无损。Part 2 的删除操作缩短了缓存，旧实现未重新映射 sink、clean、recent 三个区域，其新质量和变化量保留为 `null`。

</details>

## 四、主实验与系统效率

### 4.1 跨模型有效性

[主线复评](https://github.com/asdf12221/agents/tree/6cef77586624415ccbee479b419156e7508320da/results/contextpollute_mainline_audit_20261212) 使用原始解析器和评测器，对 V9、V10 的 73,625 份已保存输出重新判分，七项检查均与归档一致。每个模型分别拟合轻量探针。五个模型的污染视图增益区间均高于零。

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

### 4.2 系统效率与显存

两组微基准使用合成 token 序列和固定的 32 步解码。表中的加速比等于重新预填充并解码的耗时除以复用缓存、执行 D5 并解码的耗时。D5 操作一列仅计旋转本身。

| 模型与实验 | 批量 | 上下文长度 | D5 操作 | D5 总耗时 | 重算总耗时 | 加速比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Qwen3-4B · 长上下文](results/contextpollute_v11_stress_pagedkv_qwen4b/stress_pagedkv.summary.txt) | 1 | 16,384 | 4.99 ms | 811.3 ms | 2,101.6 ms | **2.59×** |
| [Qwen3-8B · 长上下文](results/contextpollute_v11_stress_pagedkv_qwen8b/stress_pagedkv.summary.txt) | 1 | 16,384 | 4.52 ms | 896.8 ms | 2,783.5 ms | **3.10×** |
| [Qwen3-4B · 批处理](results/contextpollute_v12_concurrent_qwen4b/concurrent.summary.txt) | 4 | 8,192 | 6.81 ms | 980.7 ms | 3,110.3 ms | **3.17×** |
| [Qwen3-8B · 批处理](results/contextpollute_v12_concurrent_qwen8b/concurrent.summary.txt) | 8 | 2,048 | 4.48 ms | 953.7 ms | 2,538.0 ms | **2.66×** |

在 4B、批量 4、长度 8,192 的配置下，Delete-and-Shift 的缓存操作耗时 40.67 ms，约为 D5 的 6 倍。计入解码后，Delete-and-Shift 总耗时 929.2 ms，反而比 D5 少 51.5 ms。**算子加速与端到端加速要分开比较。**

在批处理微基准的 14 个已完成配置中，D5 的 PyTorch 峰值已分配显存均低于重新预填充和 D2。以 4B、批量 4、长度 8,192 为例，三者分别为 17,826、19,201 和 18,284 MB。该配置下 D2 的 4D 偏置实现耗时约为 D5 的 2.36 倍。显存不足而跳过的配置未纳入比较。[4B 逐配置数据](results/contextpollute_v12_concurrent_qwen4b/concurrent.jsonl) · [8B 逐配置数据](results/contextpollute_v12_concurrent_qwen8b/concurrent.jsonl)

这些时间覆盖给定片段后的缓存操作和解码，未单独测量 D3 定位开销。D5 保留 KV 布局，无需构造额外的 4D 注意力偏置。实际是否调用 FlashAttention 融合内核、PagedAttention 的物理碎片率及生产环境吞吐仍需在目标引擎上测量。

### 4.3 动态方案的验收标准

V15/V16 的核心检验是能否在同一批原始与污染历史上保住污染视图收益，同时减少干净视图的损失。完整报告将同时给出两种视图的配对区间、误触发率、由对变错的题数、工具名与参数准确率，以及动态恢复和前缀重放的额外耗时。**干净上下文零伤害仍是待验证目标。**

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
