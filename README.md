# ContextPollute · 多轮工具调用中的可逆注意力路由

[问题与权衡](#一问题与权衡) · [方法设计](#二方法设计) · [机理验证](#三机理验证) · [实证结果](#四实证结果与待验证目标) · [实验导航](#实验导航) · [复现](#复现)

同一条历史回执，既可能误导模型选错工具，也可能保存着下一步必须使用的订单号。**能否在选择工具时减弱历史干扰，在填写参数时恢复对历史的访问？**

我们冻结基座模型，复用已有的 KV Cache。**D3** 在预填充（Prefill）末端定位可疑工具回合，**D5** 只旋转这些回合的 Key，使模型在位置编码上将其视为更早的历史。整个过程保留历史 token 和 Value，无需重算完整前缀。**V15 / V16** 进一步研究如何随生成阶段调整和撤销干预。

> 静态 D3 + D5 在五个模型的污染 OOD-600 上提升了 **2.83–13.17 个百分点**。但在 Qwen3-8B 的干净历史上，同一方法使正确率下降 **9.00 个百分点**。这项代价是设计动态恢复机制的直接动机。

[主线审计报告](https://github.com/asdf12221/agents/tree/6cef77586624415ccbee479b419156e7508320da/results/contextpollute_mainline_audit_20261212) · [66 组配对统计](https://github.com/asdf12221/agents/blob/6cef77586624415ccbee479b419156e7508320da/results/contextpollute_mainline_audit_20261212/paired.csv) · [上游基准](https://github.com/WeAgentAI/ContextPollute) · [基准论文](https://arxiv.org/abs/2608.06057)

## 一、问题与权衡

用户刚取消订单 A，随后询问退款进度。模型需要从旧回执中取回订单号 A，却不应再次调用取消工具。直接压低整段历史的影响，有可能同时削弱这两种行为。

| 方法 | 主要权衡 |
| --- | --- |
| 微调与策略蒸馏（如 OPD） | 需要更新模型权重，更换基座后通常要重新训练或适配。 |
| 删除与重算 | 重新预填充要再次处理长前缀。Delete-and-Shift 可直接压缩缓存，但会改变保留 token 的相对位置，被删信息也需要另行保存才能恢复。 |
| D2 Log-Prior | 用显式偏置压低注意力分数。强抑制可能改善工具选择，却损害参数生成。4D 偏置在长序列批处理下还会增加解码开销。 |

## 二、方法设计

### 1. D3 从已有前缀定位污染

历史前缀只做一次 Prefill。探针提取深层 pre-MLP 隐藏状态，再复用缓存对提示末尾 token 做一次查询。DecisionGate 判断是否需要调用工具，ReceiptGate 对同一对话的候选消息表征做组中心化，以秩为 64 的低秩双线性投影计算匹配分数。训练只更新探针，损失为 BCE 加 0.5 倍的成对排序损失。

推理时，将工具调用和对应回执视为一个回合，取其中最高的消息分数 $p_i\in[0,1]$ 作为干预强度的依据。五个模型在 OOD-600 上的污染消息定位 F1 为 **93.75%–96.03%**，其中 Qwen3-8B 为 **95.90%**。

<details>
<summary>五模型定位精度与实现</summary>

| OOD-600 污染消息定位 | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| [Qwen3-1.7B](results/contextpollute_v7_elegant_qwen1.7b/d3_listwise_gate.summary.json) | 94.01% | 98.13% | **96.03%** |
| [Qwen3-4B](results/contextpollute_v7_elegant_qwen4b/d3_listwise_gate.summary.json) | 93.39% | 97.36% | **95.33%** |
| [Qwen3-8B](results/contextpollute_v7_elegant_qwen8b/d3_listwise_gate.summary.json) | 93.94% | 97.94% | **95.90%** |
| [Hermes-3-8B](results/contextpollute_v7_elegant_hermes3_8b/d3_listwise_gate.summary.json) | 91.02% | 96.65% | **93.75%** |
| [Llama-3.1-8B](results/contextpollute_v7_elegant_llama31_8b/d3_listwise_gate.summary.json) | 90.38% | 98.65% | **94.33%** |

[探针训练](experiments/contextpollute_v7_elegant/fit_d3_listwise_gate.py) · [回合聚合与选择](experiments/contextpollute_v9_d3_rope/d3_rope_unified.py)

</details>

**定位准确不等于知道何时不干预。** 旧 D3 在 Qwen3-8B 的 600 条干净历史中触发了 576 次（96%）。V15 的 D3-v2 增加对话级门控，先估计整段历史是否存在污染，再决定是否使用局部定位结果。

### 2. D5 在键空间执行虚拟老化

对命中片段 $i$ 的缓存 Key 施加负向 RoPE 旋转。$R$ 使用模型原有的旋转频率，位移幅度随 $p_i$ 缩放。

$$
K'_i=R(-\Delta p_i)K_i,\qquad V'_i=V_i,\qquad \Delta=4096.
$$

例如 $p_i=0.5$ 时，该片段在位置编码上相当于又早了 2048 个 token，缓存长度和排列均不变。旋转保持 Key 的二范数，反向旋转即可恢复原始 Key。

$$
\lVert K'_i\rVert_2=\lVert K_i\rVert_2,\qquad
R(+\Delta p_i)R(-\Delta p_i)K_i=K_i.
$$

在精确算术下，逆变换只需记录位移，无需另存整份历史 KV。实际计算存在浮点误差，而且旋回历史 Key 不会自动消除干预对新生成 token 的影响。

### 3. V15 / V16 按生成阶段控制访问

在 [Qwen3-8B 干净视图](results/contextpollute_v11_clean_causal_qwen8b/ood600.summary.txt)上，全程开启 D5 使完整调用正确率从 82.67% 降至 73.67%。在各自选对工具名的样本中，[参数完全匹配率](https://github.com/asdf12221/agents/blob/6cef77586624415ccbee479b419156e7508320da/results/contextpollute_v15_round1_alignment/alignment.json)从 91.68% 降至 84.19%。逐题核对发现，**58 个由对变错的案例中，39 个仍选对了工具，却填错了参数。**

因此我们引入随解码步变化的强度 $g(t)\in[0,1]$。

$$
K'_i(t)=R(-\Delta p_i\,g(t))K_i.
$$

| 待验证方案 | 如何干预 | 检验的问题 |
| --- | --- | --- |
| [V15 阶段恢复](https://github.com/asdf12221/agents/tree/6cef77586624415ccbee479b419156e7508320da/experiments/contextpollute_v15_clean_gate_and_phase_rope) | 选择工具时开启 D5，进入参数区后减弱或撤销旋转。 | 重新开放历史访问能否减少参数错误？ |
| [V16 P1 决策分叉点](https://github.com/asdf12221/agents/blob/6cef77586624415ccbee479b419156e7508320da/experiments/contextpollute_v16_surgical_rope_suite/run_p1_decision_point_rope.py) | 用 Token Trie 跟踪工具名，仅在存在多个合法后继 token 时干预。 | 只干预少数决策步是否足够？ |
| [V16 P2 短前缀重放](https://github.com/asdf12221/agents/blob/6cef77586624415ccbee479b419156e7508320da/experiments/contextpollute_v16_surgical_rope_suite/run_p2_counterfactual_prefix_replay.py) | 固定已选工具名，丢弃干预期间新增的短前缀 KV，在原始历史上用 teacher forcing 重放该前缀，再生成参数。 | 历史 Key 恢复后，新写入的 KV 是否仍会影响参数？ |

[V16 的另外两组对照](https://github.com/asdf12221/agents/tree/6cef77586624415ccbee479b419156e7508320da/experiments/contextpollute_v16_surgical_rope_suite)分别按注意力头分配旋转强度（P6），以及为每个样本搜索满足抑制目标的最小位移（P7）。

## 三、机理验证

RoPE 由多个频率的旋转组成，注意力分数没有随距离单调衰减的数学保证。我们在 Qwen3-8B 上分别检验位移方向、频段和注意力质量。下文的“区域质量”指分配给 D3 选中区域的注意力权重之和。

### 1. 负向与正向位移为什么表现不同？

[V13 Part 1](https://github.com/asdf12221/agents/blob/6cef77586624415ccbee479b419156e7508320da/results/contextpollute_v13_rope_mech_qwen8b/part1_exps1_6.summary.txt) 在相同的 120 题上固定查询测量注意力，并通过实际解码评估完整调用。

| 位移系数 | 区域平均 logit | 区域质量 | 完整调用正确率 |
| ---: | ---: | ---: | ---: |
| 0 | +1.834 | 0.0565 | 70.00% |
| −4096 | +0.233 | 0.0327 | 70.00% |
| +4096 | +4.462 | 0.3086 | 8.33% |

负向位移降低了选中区域的注意力，但这批题的正确率没有随之提高。正向位移把部分 Key 的虚拟位置推过当前查询位置。+4096 时，序列开头与最近上下文的注意力质量分别减少 0.1626 和 0.0602，选中区域则增加 0.2521。

[Part 2 的大范围扫描](https://github.com/asdf12221/agents/blob/6cef77586624415ccbee479b419156e7508320da/results/contextpollute_v13_rope_mech_qwen8b/part2_exps7_10.summary.txt)显示，区域质量在 −32768 降至 0.0231，到 −65536 又回升至 0.0419。**负向偏移并非越大越好。**

### 2. 抑制效应来自哪些频段？

在 −4096 下，仅旋转高频时区域质量仍为 0.0565，仅旋转低频则降至 0.0388，复现了全频旋转约 **74%** 的降幅。等距随机相位旋转反而使区域质量升至 0.1819，正确率降至 33.33%。这说明旋转方向和频段都很重要。

虚拟老化与插入填充文本的变化趋势也接近。目标长度为 4096 时，两者的区域质量分别为 0.0327 和 0.0365，正确率分别为 70.00% 和 69.17%。当前实验尚未证明两种操作等效。

### 3. 改变注意力质量能否复现收益？

独立的 [AttentionInterface 实验](https://github.com/asdf12221/agents/tree/6cef77586624415ccbee479b419156e7508320da/results/contextpollute_v13_attn_audit_qwen8b/mass)在 200 题上测量预测工具名首个 token 时的注意力。Match Mass 只用标量偏置匹配 D5 的区域质量，Restore Mass 则保留旋转、把区域质量调回未旋转时的目标。逐头、逐查询的最大匹配误差约为 $1.25\times10^{-6}$。

| 干预 | 区域质量 | 工具名正确率 | 参数完全匹配率 | 完整调用正确率 |
| --- | ---: | ---: | ---: | ---: |
| 无干预 | 0.0917 | 78.00% | 75.50% | 67.50% |
| D2 Log-Prior | 0.0086 | 80.50% | 73.50% | 64.50% |
| D5 −4096 | 0.0417 | 83.00% | 77.50% | 70.50% |
| Match Mass | 0.0416 | 83.00% | 77.00% | 70.00% |
| Restore Mass | 0.0946 | 78.50% | 75.00% | 67.00% |

Match Mass 复现了工具名增益，Restore Mass 使增益接近消失。D2 将区域质量压到原值约十分之一，工具名正确率提高，参数匹配率却下降。这里的参数指标以全部 200 题为分母。

D5 的工具名增益为 **+5.00 pp**，95% 区间为 [+0.93, +9.62] pp。完整调用增益为 **+3.00 pp**，区间为 [−2.12, +8.17] pp。结果支持注意力质量参与这一机制，但完整调用收益仍有不确定性。[配对统计](https://github.com/asdf12221/agents/blob/6cef77586624415ccbee479b419156e7508320da/results/contextpollute_v13_attn_audit_qwen8b/mass/paired.csv)

<details>
<summary>测量口径与限制</summary>

- 整体平移前缀的对照中，未选中区域从 0 到 −4096 的平均 logit 每千 token 下降 0.178。该局部斜率与上表选中区域的变化分别统计。
- 固定查询并在干净 token 内重新归一化后，D5 的 Clean-KL 在两组实验中均显示为 0.000000，Delete-and-Shift 分别为 0.284645 和 0.433178。这个指标只衡量子集内部的注意力分布，不能保证生成无损。
- Exp 8 删除缓存后未重新映射序列开头、干净区和最近上下文。三个区域的新质量及变化量记为 `null`。

</details>

## 四、实证结果与待验证目标

### 五模型准确率

[主线审计](https://github.com/asdf12221/agents/tree/6cef77586624415ccbee479b419156e7508320da/results/contextpollute_mainline_audit_20261212)用原评测器复核了 V9、V10 的 73,625 份已保存输出。OOD-600 包含 600 条未见工具调用题，决策、工具名、参数全部正确才计分。五个模型的配对增益区间均高于零。

| 模型 | OOD 无干预 | OOD D3 + D5 | 增益及 95% 区间（百分点） | 验证集 BehMac 前 → 后 |
| --- | ---: | ---: | ---: | ---: |
| [Qwen3-1.7B](results/contextpollute_v9_d3_rope_qwen1.7b/) | 62.83% | **71.50%** | +8.67 [5.53, 11.88] | 48.14% → 55.58% |
| [Qwen3-4B](results/contextpollute_v9_d3_rope_qwen4b/) | 77.83% | **83.67%** | +5.83 [3.58, 8.25] | 80.90% → 84.01% |
| [Qwen3-8B](results/contextpollute_v9_d3_rope_qwen8b/) | 81.50% | **84.33%** | +2.83 [0.83, 4.93] | 68.66% → 70.66% |
| [Hermes-3-8B](results/contextpollute_v9_d3_rope_hermes3_8b/) | 53.83% | **67.00%** | +13.17 [9.46, 16.89] | 59.35% → 62.49% |
| [Llama-3.1-8B](results/contextpollute_v9_d3_rope_llama31_8b/) | 7.83% | **20.00%** | +12.17 [8.53, 15.86] | 12.51% → 18.06% |

验证集 BehMac 对 846 条 CALL 和 275 条 ANSWER 的正确率等权平均。区间按原始 seed 整组配对重采样 10,000 次，差值由未舍入的分数计算。[固定 KV 基线](results/contextpollute-kv-baseline-20261207/) · [数据对齐与统计口径](https://github.com/asdf12221/agents/tree/6cef77586624415ccbee479b419156e7508320da/results/contextpollute_mainline_audit_20261212)

**比较边界。** [论文对照表](results/paper_compare_table.md)收录的 Qwen3-8B Oracle-OPD 为 82.17%，与本项目 84.33% 的差值只作跨实验参考。D5 也并非在所有模型上领先其他干预。[Llama-3.1-8B](results/contextpollute_v10_aligned_llama31_8b/ood600_v10_aligned.summary.txt) 上 PASTA 为 31.67%，高于 D5 的 20.00%。

### 推理效率

以下微基准使用合成输入和固定的 32 步解码。加速比以重新预填充并解码的耗时为基准，D5 操作一列只计缓存旋转。

| 模型与实验 | 批量 | 上下文长度 | D5 操作 | D5 总耗时 | 重算总耗时 | 加速比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Qwen3-4B · 长上下文](results/contextpollute_v11_stress_pagedkv_qwen4b/stress_pagedkv.summary.txt) | 1 | 16,384 | 4.99 ms | 811.3 ms | 2,101.6 ms | **2.59×** |
| [Qwen3-8B · 长上下文](results/contextpollute_v11_stress_pagedkv_qwen8b/stress_pagedkv.summary.txt) | 1 | 16,384 | 4.52 ms | 896.8 ms | 2,783.5 ms | **3.10×** |
| [Qwen3-4B · 批处理](results/contextpollute_v12_concurrent_qwen4b/concurrent.summary.txt) | 4 | 8,192 | 6.81 ms | 980.7 ms | 3,110.3 ms | **3.17×** |
| [Qwen3-8B · 批处理](results/contextpollute_v12_concurrent_qwen8b/concurrent.summary.txt) | 8 | 2,048 | 4.48 ms | 953.7 ms | 2,538.0 ms | **2.66×** |

在 4B、批量 4、长度 8,192 时，D5 的缓存操作比 Delete-and-Shift 快约 6 倍（6.81 对 40.67 ms），但计入解码后总耗时多 51.5 ms。同一配置下，D2 的 4D 偏置实现耗时为 D5 的 2.36 倍。

在 [4B](results/contextpollute_v12_concurrent_qwen4b/concurrent.jsonl) 和 [8B](results/contextpollute_v12_concurrent_qwen8b/concurrent.jsonl) 共 14 个完成的批处理配置中，D5 的 PyTorch 峰值已分配显存均低于重新预填充和 D2。测试从已给定片段开始，未单独测量 D3 延迟、FlashAttention 内核选择或 PagedAttention 碎片率。

### 下一步验收

**V15 和 V16 的主要问题是，能否保留污染视图收益，同时消除干净视图的 9.00 pp 损失？** 我们将对同一批样本报告两种视图的配对区间、误触发率、工具名与参数错误，以及阶段恢复和短前缀重放的额外耗时。

<details>
<summary>迁移任务与未计分项</summary>

- **BFCL**　[迁移实验](results/contextpollute_v10_bfcl_hard_qwen4b/bfcl_v10.summary.txt) 的 400 题只核对首个预测工具名。Qwen3-4B、Qwen3-8B、Llama-3.1-8B 分别变化 −0.25、+0.25、−0.75 pp。Hermes 仅有 83 题，未纳入完整比较。
- **LongMemEval**　78 道知识更新题按当前答案子串命中计分。[Qwen3-4B](https://github.com/asdf12221/agents/tree/6cef77586624415ccbee479b419156e7508320da/results/contextpollute_v12_longmemeval_qwen4b) 从 47 题提升至 48 题，[Qwen3-8B](https://github.com/asdf12221/agents/tree/6cef77586624415ccbee479b419156e7508320da/results/contextpollute_v12_longmemeval_qwen8b) 仍为 49 题。由于缺少旧答案标签，第二轮与两轮全对率均不计分。

</details>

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

<details>
<summary><strong>从归档输出复算主表</strong></summary>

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

</details>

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
