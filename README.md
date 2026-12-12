# ContextPollute · 冻结模型的推理期可逆 RoPE 注意力路由

在多轮工具调用 Agent 中，历史失败或无关的工具回执会留在上下文中误导当前决策（**上下文污染**），而直接物理删除历史又会破坏 Prefix Cache、打乱干净上下文的相对位置几何，并永久丢失后续填参数所需的实体信息（如订单号、用户 ID）。

本项目研究**不微调基座模型、不重算 Prefill、保值且可逆**的推理期抗污染框架：**单次前向轻量定位（D3）+ 键空间负向 RoPE 虚拟老化（D5）+ 生成期动态可逆访问控制（v15 / v16）**。实验基于 [ContextPollute-Bench](https://github.com/WeAgentAI/ContextPollute)（[论文](https://arxiv.org/abs/2608.06057)），验证集包含 1,121 条 CALL/ANSWER 样本（按 `seed_id` 分组 5 折折外评估，257 seeds），OOD-600 包含 600 条未见工具 CALL 样本（328 seeds，与验证集零重叠）。

## 核心方法主线

1. **阶段一 · 单次前向定位（D3，~3.7 ms）**：在 Prefill 末端复用深层 `pre-MLP` 表征，通过 `DecisionGate` 与组中心化低秩双线性 `ReceiptGate`（`rank=64`，`BCE + 0.5·MarginRanking`）输出各历史片段的污染概率 $p_i \in [0,1]$。5 个跨家族模型在 OOD-600 未见工具上的定位 F1 均 **> 93.7%**（Qwen3-8B 为 `95.90%`）。
2. **阶段二 · 键空间负向 RoPE 虚拟老化（D5，~4.5 ms）**：保持 Value 不变，仅在中高层 KV Cache 中对污染片段的 Key 原地施加负向旋转偏移 $K'_i = R(-4096 \cdot p_i)K_i$。该操作保持 Key 范数等距不变、干净区内部注意力零畸变（`Clean-KL = 0.000000`）、兼容 FlashAttention / PagedKV，且代数严格可逆（$R(+4096p_i)R(-4096p_i)K_i = K_i$）。对位置衰减较平坦的基座（如 Llama-3.1-8B），提供只读 KV 的 Logit 层补充算子 **D2**。
3. **阶段三 · 干净视图零伤害与动态可逆控制（v15 / v16，验证中）**：针对旧版 D3 在纯干净对话中的高误触发问题，引入全局污染存在性校准门控（`D3-v2`），并利用 RoPE 可逆性探索**分阶段恢复（v15）**、**决策分叉点干预（v16 方案一）**与**反事实短前缀重放（v16 方案二）**，实现“选工具时屏蔽污染、填参数时无损回读历史”。

---

## 核心实验结果

### 1. 五模型 OOD-600 与验证集主表（已通过 73,625 条归档预测全量复评）

同模型、同一样本按 `seed_id` 聚类配对重采样 10,000 次计算 95% 置信区间；OOD-600 全部为 CALL，按决策、工具名和参数全部正确计分（完整审计见 [主线审计报告](https://github.com/asdf12221/agents/blob/e3638ef06b65416883387ec18303d4b8f4c3ff8d/results/contextpollute_mainline_audit_20261212/README.md)）。

| 模型 | OOD-600（Vanilla → D3+D5） | 增益与 95% CI（pp） | 胜 / 负 | 验证集 1,121 题 BehMac |
| --- | ---: | ---: | ---: | ---: |
| **Qwen3-1.7B** | 62.83% → **71.50%** | +8.67 [5.53, 11.88] | 74 / 22 | 48.14% → 55.58% |
| **Qwen3-4B** | 77.83% → **83.67%** | +5.83 [3.58, 8.25] | 39 / 4 | 80.90% → 84.01% |
| **Qwen3-8B** | 81.50% → **84.33%** | +2.83 [0.83, 4.93] | 27 / 10 | 68.66% → 70.66% |
| **Hermes-3-8B** | 53.83% → **67.00%** | +13.17 [9.46, 16.89] | 102 / 23 | 59.35% → 62.49% |
| **Llama-3.1-8B** | 7.83% → **20.00%** *(D3+D2: 30.50%)* | +12.17 [8.53, 15.86] | 88 / 15 | 12.51% → 18.06% |

- 在对齐的外部基线评测（V10）中，Qwen3-4B 与 Hermes-3-8B 的 `D3+D5` 显著超越全部 6 个外部基线；Qwen3-8B（`84.33%`）高于论文 8×H20 微调的 Oracle-OPD（`82.17%`）。
- **干净视图边界（旧版 D3 门控，v15 待修复）**：在 Qwen3-8B 原始干净上下文（`82.67%`）上，旧版组中心化 D3 误触发率达 `96.0%`（576/600），使完整正确率降至 `73.67%`（`-9.00 pp`，胜/负 `4 / 58`，其中选对工具名条件下的参数精确匹配从 `91.68%` 降至 `84.19%`）。因此旧版 D3 不推荐无条件启用，需以 `v15` / `v16` 的两视图验收为准（[V11 审计](results/contextpollute_v11_clean_causal_qwen8b/ood600.summary.txt) · [V15 对齐审计](https://github.com/asdf12221/agents/blob/e3638ef06b65416883387ec18303d4b8f4c3ff8d/results/contextpollute_v15_round1_alignment/alignment.json)）。

### 2. RoPE 机理闭环（Qwen3-8B，V13 Part 1–2 & AttentionInterface 审计）

针对“为何负向旋转抑制污染而正向旋转崩盘”，已完成受控机理验证（[V13 Part 1](https://github.com/asdf12221/agents/blob/e3638ef06b65416883387ec18303d4b8f4c3ff8d/results/contextpollute_v13_rope_mech_qwen8b/part1_exps1_6.summary.txt) · [V13 Part 2](https://github.com/asdf12221/agents/blob/e3638ef06b65416883387ec18303d4b8f4c3ff8d/results/contextpollute_v13_rope_mech_qwen8b/part2_exps7_10.summary.txt) · [AttentionInterface 审计](https://github.com/asdf12221/agents/tree/e3638ef06b65416883387ec18303d4b8f4c3ff8d/results/contextpollute_v13_attn_audit_qwen8b/)）：

- **单调近因衰减 vs 正向边界崩盘（Exp 1, 5, 9）**：负向位移下污染区平均 logit（`+1.834 → +0.233` at `-4096` → `-0.320` at `-8192`）与注意力质量 $A_{\text{poll}}$（`0.0565 → 0.0327 → 0.0231` at `-32768`）严格单调衰减（固有斜率 $\kappa = +0.178$ logit / 1k tok），直至 `-65536` 才出现低频混叠回弹；正向 `+4096` 使 $A_{\text{poll}}$ 飙升至 `0.3086`（从 Sink / Recent 分别抢走 `0.1626` / `0.0602` 注意力），准确率崩盘至 `8.33%` 并诱发复读退化。
- **低频先验主导，排除“随机相位破坏”假说（Exp 2, 3, 7）**：等距随机相位对照反而使 $A_{\text{poll}}$ 升至 `0.1819`、准确率跌至 `33.33%`；三频段消融显示高频旋转几乎无效（`0.0565`），而低频子空间单独即可捕获主要抑制效果（`0.0388`），且虚拟老化 `-L` 与真实插入 `L` 个物理占位 token 的衰减曲线高度吻合（`L=4096` 时 `0.0327` vs `0.0365`）。
- **注意力质量中介与零 Clean 畸变（Exp 4, 8 & `mass` N=200）**：`D5` 的干净区内部 `Clean-KL = 0.000000`（`delete_and_shift` 为 `0.285–0.433`）。在 `mass` 精确匹配实验中（匹配误差 `1.25e-6`），仅用标量偏置复现同等注意力压缩（`0.0917 → 0.0417`）的 `match_-4096` 几乎完全复现 D5 增益（`tool_name: 78.0% → 83.0%`，`behavior: 67.5% → 70.0%`）；保留旋转但拉回原注意力的 `restore_-4096` 使增益归零（`67.0%`）。

### 3. 系统效率与长上下文推理基准（单卡 RTX 4090 24GB）

| 场景 | 模型与配置 | Re-Prefill | `d2_4d` (4D Bias) | `del_shift` (算子) | **D5 RoPE (算子)** | 相对 Re-Prefill 加速 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Paged-KV** | Qwen3-8B `L=16384` | 2783.5 ms | 2077.8 ms | — | **896.8 ms** (4.52 ms) | **3.10×** |
| **Paged-KV** | Qwen3-4B `L=16384` | 2101.6 ms | — | — | **811.3 ms** (4.99 ms) | **2.59×** |
| **并发批处理** | Qwen3-8B `B=4, L=4096` | 2565.0 ms | 1642.7 ms | 925.1 ms (15.30 ms) | **953.6 ms** (4.53 ms) | **2.69×** |
| **并发批处理** | Qwen3-4B `B=4, L=8192` | 3110.3 ms | 2311.4 ms | 929.2 ms (40.67 ms) | **980.7 ms** (6.81 ms) | **3.17×** |
| **并发批处理** | Qwen3-4B `B=8, L=4096` | 2964.2 ms | 2345.4 ms | 944.0 ms (40.68 ms) | **997.3 ms** (6.85 ms) | **2.97×** |

- 算子耗时恒定在 **4.4–6.8 ms**（高并发下比 `delete_and_shift` 的 `40.7 ms` 快 **6×**），峰值显存低于 `Re-Prefill` 与 `d2_4d`。
- 在官方 LongMemEval（78 题，[Qwen3-8B](https://github.com/asdf12221/agents/blob/e3638ef06b65416883387ec18303d4b8f4c3ff8d/results/contextpollute_v12_longmemeval_qwen8b/longmemeval.summary.txt) / [Qwen3-4B](https://github.com/asdf12221/agents/blob/e3638ef06b65416883387ec18303d4b8f4c3ff8d/results/contextpollute_v12_longmemeval_qwen4b/longmemeval.summary.txt)）上验证了真实长对话零伤害与 **4.83–4.88 ms** 的差分恢复延迟。

---

## 实验代码与结果索引

| 模块 | 代码入口 | 已归档结果 |
| --- | --- | --- |
| **D3 定位器与 V9 五模型主实验** | [V7 D3](experiments/contextpollute_v7_elegant/) · [V9 主线](experiments/contextpollute_v9_d3_rope/) · [V9 汇总](experiments/contextpollute_v9_paper_compare/) | [主线审计](https://github.com/asdf12221/agents/tree/e3638ef06b65416883387ec18303d4b8f4c3ff8d/results/contextpollute_mainline_audit_20261212/) · [V9 对比表](results/paper_compare_table.md) |
| **外部对齐基线与 BFCL 迁移** | [V10 对齐与跨基准](experiments/contextpollute_v10_aligned_and_cross/) | [V10 Qwen8B](results/contextpollute_v10_aligned_qwen8b/) · [V10 BFCL](results/contextpollute_v10_bfcl_hard_qwen8b/) |
| **干净视图审计、Paged-KV 与 RAG** | [V11 机制与真实基准](experiments/contextpollute_v11_mechanistic_and_realworld/) | [V11 双视图](results/contextpollute_v11_clean_causal_qwen8b/) · [Paged-KV](results/contextpollute_v11_stress_pagedkv_qwen8b/) |
| **流式引擎、并发吞吐与 LongMemEval** | [V12 零泄漏流式套件](experiments/contextpollute_v12_fixed_zero_leak/) | [并发基准](results/contextpollute_v12_concurrent_qwen8b/) · [LongMemEval](https://github.com/asdf12221/agents/tree/e3638ef06b65416883387ec18303d4b8f4c3ff8d/results/contextpollute_v12_longmemeval_qwen8b/) |
| **RoPE 机理深度解剖** | [V13 16 项实验](experiments/contextpollute_v13_rope_mechanism/) · [AttentionInterface 5 项审计](experiments/contextpollute_rope_mechanism/) | [V13 Part 1–2](https://github.com/asdf12221/agents/tree/e3638ef06b65416883387ec18303d4b8f4c3ff8d/results/contextpollute_v13_rope_mech_qwen8b/) · [Attn 审计](https://github.com/asdf12221/agents/tree/e3638ef06b65416883387ec18303d4b8f4c3ff8d/results/contextpollute_v13_attn_audit_qwen8b/) |
| **Clean 校准门控与外科手术式 RoPE** | [V15 阶段自适应](https://github.com/asdf12221/agents/tree/e3638ef06b65416883387ec18303d4b8f4c3ff8d/experiments/contextpollute_v15_clean_gate_and_phase_rope/) · [V16 方案一/二/六/七](https://github.com/asdf12221/agents/tree/e3638ef06b65416883387ec18303d4b8f4c3ff8d/experiments/contextpollute_v16_surgical_rope_suite/) | [V15 对齐审计](https://github.com/asdf12221/agents/tree/e3638ef06b65416883387ec18303d4b8f4c3ff8d/results/contextpollute_v15_round1_alignment/) *(正式实验运行中)* |

---

## 快速复现

### 1. 零 GPU 复算主线配对审计与单元测试

```bash
git clone --branch exp/runtime-steering https://github.com/asdf12221/agents.git
cd agents

# 复算 73,625 条归档预测的 66 组配对置信区间
python scripts/audit_mainline.py

# CPU 离线校验 RoPE 物理等距性、频带与阶段恢复逻辑（无需模型权重）
python experiments/contextpollute_rope_mechanism/test_physics.py
python experiments/contextpollute_v15_clean_gate_and_phase_rope/test_v15_kit.py
python experiments/contextpollute_v16_surgical_rope_suite/test_v16_kit.py
```
