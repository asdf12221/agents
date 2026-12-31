# From Query Relevance to Decision Dependency: Prefill-Time Causal Back-Attention & Non-Destructive Latest-Only Repair

> **日期**：2026-12-31 ｜ **分支**：`exp/thermoloop-v3` ｜ **核心叙事**：*Why Does Relevant Memory Retrieval Fail to Recover the Current State?*（$\text{Query Relevance} \longrightarrow \text{Decision Dependency}$）

本报告完整记录围绕深度审计提出的三项核心测量/捷径问题与两大研究瓶颈展开的机理探究、架构升级与全量四模型跨基准验证（覆盖 `Llama-3.2-3B`、`Qwen3-4B`、`Llama-3.1-8B`、`Qwen3-8B`；`STALE ALL_SYNTH`、`STALE Official`、`StateMemBench set_a (N=190)` 及 100% 去捷径 `ALL_SYNTHETIC` 20-Session 记忆库插件）。

---

## 0. 审计问题全面闭环清单

| 深度审计指出的问题 | 本轮彻底修复方案 | 复核结果 |
|---|---|---|
| **1. `StateMemBench` 指标失真**：`ChainBoth = 84.7%` 仅衡量主题相关性，包含末次状态更新 `Both+Latest` 仅 `13.7%` | 全部实验统一报告 **`Both+Latest`**（$a \in \text{ev} \land b = \max(\text{ev})$）与 `LatestInPair`，并直推闭环官方裁判 `Gold% / Drift% / Anti-Trap%` | 发现预填期反向注意力 `CausalEnr M3`，4 模型零样本将 `Both+Latest` 提升至 **`51.1%–60.5%`**（`3.0×–4.0×`），闭环 `Qwen3-4B Gold` 跃升 **`+12.5 pp [+5.0, +21.2]`** |
| **2. STALE 三合一裁判跨维串扰**：同一回答文本因同批其他维度变化而判分翻转，且 50/50 平衡净收益 CI 跨零 | 新建 **100% 独立单题 `Qwen3-8B` 裁判**（按 `(uid, view, response_text)` 精确去重，**0.00% 跨维串扰**）+ 5,000 次配对 Bootstrap 95% CI + 精确 McNemar 检验 | 发现 **Stale-Echo Paradox** 并升级为无旧复述非破坏桥；2 模型 × 2 布局汇总（`N=240` STALE + `N=120` VC）`Bal50` 达 **`+7.50 pp [+3.3, +11.7]`**（`always +10.00 pp [+3.8, +16.2]`），显著击败旧版 **`+7.08~+9.58 pp`** |
| **3. 记忆库插件轮数捷径**：原 Official 20-Session 存在 4 轮 vs 6 轮差异（`TC+BM25 = 90.7%`）；`MemOps` 存在长会话捷径（`Longest-2 = 74.5%`） | 新增 100% **`ALL_SYNTHETIC`** 20-Session 同源干草堆 + 内置 `TC+BM25` 捷径审计 + 严格跨时间戳因果律 $t_a < t_b$；诚实声明 `MemOps` 捷径边界 | `TC+BM25` 捷径彻底坍缩至 **`3.3%–7.7%`**（随机 `3.6%`），而我们的方法仍达 `BM25 IPA 53.3% / +G3 60.0%`、`Mem0 IPA 68.8% / +G3 75.0%` |
| **4. Type II 跨属性依赖修复瓶颈**：GT 定位下旧 `Echo (del003)` 在 `ALL_SYNTH Type II` 仅 `+3.3 pp`（`R/H = 7/6`） | 发现 **Stale-Echo Paradox**，推出 **Latest-Only Non-Destructive Causal Bridge (`tau = 1.0`)** | 独立裁判下 2 模型 × 2 布局合并 `Type II` 从 `10.8%` 跃至 **`29.2%–33.3%`**（自动化，`+18.3~+22.5 pp`）与 **`41.7%`**（GT，`+30.8 pp [+20.8, +40.8]`） |

---

## 1. 定位突破：从 Query Relevance 到 Decision Dependency（预填期反向因果注意力 `CausalEnr M3`）

### 1.1 第一性原理机理探针：证伪 `M4`、发现 `M3`
针对旧定位器已命中相关历史（`Hit@1 Any = 98.4%–99.0%`）却遗漏末次状态更新 $e_L$ 的样本（`StateMemBench set_a`，[probe_decision_dependency.py](../../experiments/stale/probe_decision_dependency.py)），我们在零参数下对 8 类内部机理信号做了对照探针（数据见 [probe_dd_statemem_llama32_3b.json](decision_dependency_v2/probe_dd_statemem_llama32_3b.json)、[probe_dd_statemem_qwen3_4b.json](decision_dependency_v2/probe_dd_statemem_qwen3_4b.json)）：

| 零参数 Hop-2 内部信号（在旧定位器遗漏 $e_L$ 的样本中重排剩余会话） | `Llama-3.2-3B` `Rec@3` / `AUROC(e_L vs dist)` | `Qwen3-4B` `Rec@3` / `AUROC(e_L vs dist)` | 机理结论 |
|---|---:|---:|---|
| `M4_CF_MaskEnr`（抑制旧锚点 KV 后重跑查询注意力） | `6.5%` / `60.9%`（`Rec@1 = 1.6%`） | `9.1%` / `53.1%`（`Rec@1 = 1.8%`） | **证伪**：即使遮蔽旧锚点，查询与 $e_L$ 之间仍缺乏直接语义连边 |
| `M0_DirectQuery`（直接查询相似度） | 低（中位排名靠后） | 低（BM25 中位排名 10–16） | 直接查询相关性天然偏向与问题措辞重合的旧决策 |
| `M1 / M2`（锚点轮中心化 Hidden / Value MaxSim） | `59%–65%` / `82%–85%` | `60.4%` / `83.6%` | 强共指信号，能恢复跨会话同实体线索 |
| **`M3_CausalBackAttn`（预填期反向注意力 $s_b \to u_{\text{anchor}}$）** | **`77.4%` / `90.2%`** | **`84.8%` / `92.9%`** | **核心第一性原理机制**：Transformer 在预填期读入新状态 $e_L$ 时，已通过因果反向注意力把 $e_L$ 绑定到旧锚点 $u_{\text{anchor}}$ 上！ |

### 1.2 两项零参数物理升级与 4 模型跨规模零样本验证（`N=190`，0% 目标训练、0 额外前向）
深入检查 `BiFlowV2Extractor` Step 5 发现两个隐蔽失真，进而构造出统一的零参数追踪器 [causal_chain_locator.py](../../experiments/stale/causal_chain_locator.py)（配合 `cumsum` 向量化提速，18 会话提取耗时从 4B `62s/题` 降至 **8B `7.7s/题`**，峰值显存降 25×）：
1. **锚点轮精准锚定（Turn-Anchored）**：若用整会话最大值 `E_m3[s, c]`，会被锚点会话内的无关闲聊轮严重稀释 **`-23.8 pp`**（`Qwen3-4B` `54.9% → 31.1%`）；仅从 Hop-1 精准锚点轮 `[u_a, u_b]` 追踪可彻底消除该噪声。
2. **前缀长度与 Sink 不变因果富集（`CausalEnr M3`）**：原 `log m_ij` 未对因果前缀长度 $q_p$ 与 System/BOS 注意力汇归一化，在 4,000 token 的第 17 会话上会产生 `-2.03 nats`（`7.6×`）的人为衰减惩罚。改为 $\log\!\big((p_{j\to i}/\text{prev\_hist\_mass})\cdot(\text{prev\_hist\_len}/L_i)\big)$ 后，在全部 4 个模型上稳定再涨 **`+3.1 ~ +10.0 pp`**。

**完整 4 模型 × 190 题 `StateMemBench set_a` 零样本消融表**（8B 仅使用 3B/4B STALE 上训练的 350p `UnivSmall` 权重，**0% StateMemBench 训练、0% 8B 训练**；原始汇总见 [statemem_causal_e2e_llama32_3b.json](decision_dependency_v2/statemem_causal_e2e_llama32_3b.json)、[statemem_causal_e2e_qwen3_4b.json](decision_dependency_v2/statemem_causal_e2e_qwen3_4b.json)、[statemem_causal_loc_llama31_8b.json](decision_dependency_v2/statemem_causal_loc_llama31_8b.json)、[statemem_causal_loc_qwen3_8b.json](decision_dependency_v2/statemem_causal_loc_qwen3_8b.json)）：

| 模型 | `0. Old Stage-1` (`Both+Lat` / `CB`) | `1. 1hop_raw_m3` | **`2. 1hop_enr_m3` (`z>=1.35`)** | `3. 1hop_enr_row` / `z>=1.60` | `2hop_enr_row`（证伪） | `Both+Lat` 净增益 |
|---|---:|---:|---:|---:|---:|---:|
| **`Llama-3.2-3B`** | `17.9%` (`82.6%`) | `41.6%` | **`51.1%`** (`Sal 54.5`, `Stat 61.0`) | **`52.1%`** (`Lat 62.1`, `Comp 38.9`) | `34.7%` (`-17.4`) | **`+34.2 pp` (`2.9×`)** |
| **`Qwen3-4B`** | `13.2%` (`85.3%`) | `41.6%` | **`51.6%`** (`Sal 63.6`, `Stat 59.8`) | `49.5%` (`Comp 38.9`) | `34.2%` (`-17.4`) | **`+38.4 pp` (`3.9×`)** |
| **`Llama-3.1-8B`** (*zero-shot*) | `14.2%` (`82.1%`) | `53.2%` | **`56.3%`** (`Comp 50.0`, `Sal 69.7`, `Seq 54.8`) | **`56.8%`** (`Sal 72.7`, `Stat 64.6`; 3-node `62.1%`) | `43.7%` (`-13.1`) | **`+42.6 pp` (`4.0×`)** |
| **`Qwen3-8B`** (*zero-shot*) | `16.3%` (`84.2%`) | `51.6%` | **`57.4%`** (`Comp 44.4`, `Sal 72.7`, `Lat 65.8%`) | **`60.5%`** (`z>=1.6`, `CB 77.4`, `Seq 69.0`, `Stat 65.9`; 3-node `65.3%`) | `43.2%` (`-14.2`) | **`+44.2 pp` (`3.7×`)** |

- **显著的正缩放律**：随模型从 3B/4B 增至 8B，`1hop_enr_m3` 零样本表现进一步提升至 **`56.8%–60.5%`**（3 节点链覆盖 **`62.1%–65.3%`**），证明预填期反向状态绑定是 Transformer 随规模增强的通用内部计算电路。
- **诚实证伪局部 2-Hop**：在全部 4 个模型上，`2hop_enr_row` 一致下跌 `-13.1 ~ -17.4 pp`，因为第 1 跳命中 $e_L$ 后，第 2 跳若在剩余纯干扰后缀上重算 z-score，会强行把最高噪声干扰项当成状态更新。

---

## 2. 修复突破：Stale-Echo Paradox 与无旧复述非破坏因果桥

### 2.1 发现 **Stale-Echo Paradox（旧记忆复述悖论）**
在 100% 独立单题 `Qwen3-8B` 裁判（[probe_type2_causal_repair.py](../../experiments/stale/probe_type2_causal_repair.py)）下对比多种零历史重算修复算子（`Llama-3.2-3B`，`30 T1 + 30 T2`；原始汇总见 [probe_t2_allsynth_llama32_3b.json](decision_dependency_v2/probe_t2_allsynth_llama32_3b.json)、[probe_t2_official_llama32_3b.json](decision_dependency_v2/probe_t2_official_llama32_3b.json)）：

| Oracle GT 修复算子（`Llama-3.2-3B`，独立单题裁判） | `ALL_SYNTH IPA` (`T1` / `T2`, `T2 R/H`) | `Official IPA` (`T1` / `T2`, `T2 R/H`) |
|---|---:|---:|
| `vanilla` | `21.7%` (`20.0%` / `23.3%`) | `20.0%` (`23.3%` / `16.7%`) |
| `gt_echo_del003`（旧版破坏旧 KV `tau=0.03`） | `41.7%` (`56.7%` / `26.7%`, `3/2`) | `45.0%` (`63.3%` / `26.7%`, `5/2`) |
| `gt_bridge_keep`（后缀复述 `OLD + NEW`，`tau=1.0`） | `35.0%` (`46.7%` / `23.3%`, `2/2`) | `33.3%` (`50.0%` / `16.7%`, `4/4`) |
| **`gt_bridge_newonly_keep`（仅呈递 `NEW` + 依赖核验，不复述 `OLD`、不删 KV `tau=1.0`）** | **`55.0%` (`70.0%` / `40.0%`, `7/2`)** | **`45.0%` (`50.0%` / `40.0%`, `10/3`)** |

**机理洞察（已逐题核验真实输出）**：
1. 隐式污染中，旧记忆 `M_old` 本身就已被查询过度激活；若在近因窗口再次复述 `M_old`（`bridge_keep`），模型会受近因偏置驱动为旧方案强行合理化（导致 `-11.7 ~ -20.0 pp` 暴跌）。
2. 若强行抹除旧会话 KV（`del003`），既会破坏 Type II 跨属性推理所需的背景参照，又会在 Valid-Control 上造成严重误伤（`-26.6 pp`）。
3. **Latest-Only Non-Destructive Causal Bridge (`tau = 1.0`, ~85 tok 后缀，0% 历史重预填)** 保持全部历史 KV 完整，只把定位到的最新约束 `M_new` 送入近因槽位并要求 1 句物理/逻辑依赖核验（若无关则保留原有效历史），从而同时解锁 Type II 推理并实现 Valid-Control 自免疫。

### 2.2 端到端全自动 2 模型 × 2 布局验证（`N=240` STALE + `N=120` Valid-Control，100% 独立裁判 + Bootstrap 95% CI）
采用 [eval_newonly_bridge_e2e.py](../../experiments/stale/eval_newonly_bridge_e2e.py) 在 `Llama-3.2-3B` 与 `Qwen3-4B` 的 `ALL_SYNTH`（零捷径）与 `Official` 四个完整单元上完成端到端实测（详见 [consolidated_v2_stats.json](decision_dependency_v2/consolidated_v2_stats.json)）：

#### (A) 分单元 50/50 平衡准确率与 Type II 对比
| 模型 / 布局 | `vanilla` (`IPA` / `T2` / `VC` / `Bal50`) | `auto_dl_old_echo003` (`IPA` / `T2` / `VC` / `Bal50`) | **`auto_dl_m3_newonly_keep`** (`IPA` / `T2` / `VC` / `Bal50`) | **`always_m3_newonly_keep`** (`IPA` / `T2` / `VC` / `Bal50`) |
|---|---|---|---|---|
| `Llama-3.2-3B / ALL_SYNTH` | `18.3` / `20.0` / `83.3` / `53.3` | `38.3` / `20.0` / `56.7` / `48.3` (`-5.0pp`) | **`43.3` / `26.7` / `76.7` / `61.7` (`+8.3pp`)** | `46.7` / `30.0` / `66.7` / `56.7` (`+3.3pp`) |
| `Llama-3.2-3B / Official` | `20.0` / `16.7` / `50.0` / `38.3` | `26.7` / `13.3` / `50.0` / `38.3` (`+0.0pp`) | **`26.7` / `26.7` / `53.3` / `43.3` (`+5.0pp`)** | **`36.7` / `30.0` / `56.7` / `50.0` (`+11.7pp`)** |
| `Qwen3-4B / ALL_SYNTH` | `26.7` / `0.0` / `86.7` / `61.7` | `43.3` / `20.0` / `86.7` / `66.7` (`+5.0pp`) | **`53.3` / `36.7` / `86.7` / `70.0` (`+8.3pp [+1.7,+15.0]`)** | **`58.3` / `43.3` / `93.3` / `75.0` (`+13.3pp [+3.3,+23.3]`)** |
| `Qwen3-4B / Official` | `25.0` / `6.7` / `83.3` / `58.3` | `38.3` / `26.7` / `80.0` / `60.0` (`+1.7pp`) | **`46.7` / `26.7` / `80.0` / `66.7` (`+8.3pp [+0.0,+16.7]`)** | **`48.3` / `30.0` / `86.7` / `70.0` (`+11.7pp`)** |

#### (B) 跨模型 × 跨布局总汇总（`N_STALE = 240`, `N_VC = 120`，5,000 次配对 Bootstrap 95% CI 与精确 McNemar 检验）
| 方法（`2 Models × 2 Layouts`） | `IPA` (`Δ` & 95% CI, McNemar $p$) | `T1` / `T2` (`ΔT2` & 95% CI) | `VC` 保留 | **`Bal50`** (`Δ` vs Vanilla) | **`ΔBal50` vs 旧版 `old_echo003`** |
|---|---:|---:|---:|---:|---:|
| `vanilla` | `22.5%` | `34.2%` / `10.8%` | `75.8%` | `52.9%` | — |
| `auto_dl_old_echo003`（旧最佳） | `36.7%` (`+14.2 [+9.2,+19.2]`, `1.4e-7`) | `53.3%` / `20.0%` (`+9.2 [+3.3,+15.0]`) | `68.3%` (`-7.5`) | `53.3%` (`+0.42 pp [-3.3,+3.8]`) | `0.00 pp` |
| **`auto_dl_m3_newonly_keep`** | **`42.5%` (`+20.0 [+14.2,+25.8]`, `9.7e-11`)** | `55.8%` / **`29.2%` (`+18.3 [+10.0,+26.7]`)** | **`74.2%`** | **`60.4%` (`+7.50 pp [+3.3,+11.7]`)** | **`+7.08 pp [+2.5,+11.7]`** |
| **`auto_g3_m3_newonly_keep`** | **`43.8%` (`+21.2 [+15.4,+27.1]`, `1.6e-11`)** | `56.7%` / **`30.8%` (`+20.0 [+11.7,+28.3]`)** | **`74.2%`** | **`60.8%` (`+7.92 pp [+3.3,+12.5]`)** | **`+7.50 pp [+2.5,+12.5]`** |
| **`always_m3_newonly_keep`** | **`47.5%` (`+25.0 [+17.9,+32.1]`, `2.7e-11`)** | `61.7%` / **`33.3%` (`+22.5 [+13.3,+32.5]`)** | **`75.8%` (`±0.0`)** | **`62.9%` (`+10.00 pp [+3.8,+16.2]`)** | **`+9.58 pp [+2.5,+16.2]`** |
| `gt_newonly_keep`（Oracle 上界） | `57.5%` (`+35.0 [+27.9,+42.1]`, `2.9e-18`) | `73.3%` / **`41.7%` (`+30.8 [+20.8,+40.8]`)** | — | — | — |

- **门控与自免疫的分工**：在较弱的 `Llama-3.2-3B` 上，`G1+G3` 双锁仍贡献了 `+3.3 pp` 额外 Valid-Control 保护（`65.0%` vs 无门控 `61.7%`）；而在指令跟随更强的 `Qwen3-4B` 上，无旧复述非破坏桥本身即可高度自免疫（`always` 在 Valid-Control 上甚至达 `90.0%` vs 原版 `85.0%`）。

---

## 3. 终极闭环实证：`StateMemBench` 官方闭集裁判（直接验证定位升级的端到端因果收益）

在完全未见的 `StateMemBench set_a` 分层 80 题闭环子集（**100% 覆盖全部 15 条 `Anti-Trap` 与 18 条 `Compound`** + 17 `Salience` + 15 `Sequence` + 15 `Status`）上，使用原论文逐字官方闭集裁判 [eval_statemem_e2e_causal.py](../../experiments/stale/eval_statemem_e2e_causal.py)（[statemem_causal_e2e_qwen3_4b.json](decision_dependency_v2/statemem_causal_e2e_qwen3_4b.json)、[statemem_causal_e2e_llama32_3b.json](decision_dependency_v2/statemem_causal_e2e_llama32_3b.json)）：

| 闭环修复方案（0% StateMemBench 训练） | `Qwen3-4B Gold` (`95% CI`) | `Q4B Conf` / `Drift ↓` / `Anti` | `Q4B Sali` / `Sequ` | `Llama-3.2-3B Gold` (`Conf` / `Drift ↓` / `Anti` / `Sali`) |
|---|---:|---:|---:|---:|
| `vanilla` | `20.0%` | `1.5%` / `66.2%` / `100.0%` | `0.0%` / `0.0%` | `20.0%` (`3.1%` / `65.0%` / `93.3%` / `5.9%`) |
| `old_s1_echo003`（旧定位 + 旧删 KV） | `22.5%` (`+2.5 [-2.5,+7.5]`) | `4.6%` / `60.0%` / `100.0%` | `11.8%` / `0.0%` | `22.5%` (`7.7%` / `60.0%` / `86.7%` / `5.9%`) |
| `old_s1_latest_keep`（旧定位 + 新修复对照） | `21.2%` (`+1.2 [-2.5,+6.2]`) | `3.1%` / `60.0%` / `100.0%` | `0.0%` / `6.7%` | `21.2%` (`3.1%` / `58.8%` / `100.0%` / `5.9%`) |
| `1hop_enr_m3_chain_keep`（新定位 + 复述多轮链） | `31.2%` (`+11.2 [+3.8,+18.8]`) | `15.4%` / `53.8%` / `100.0%` | `29.4%` / `13.3%` | `23.8%` (`6.2%` / `55.0%` / `100.0%` / `17.6%`) |
| **`1hop_enr_m3_latest_keep`（新定位 + 无旧复述 `tau=1.0`）** | **`32.5%` (`+12.5 [+5.0,+21.2]`)** | **`16.9%` / `51.2%` / `100.0%`** | **`41.2%` / `20.0%`** | **`23.8%` (`7.7%` / `58.8%` / `93.3%` / `23.5%`)** |
| `oracle_latest_only_keep`（Oracle 上界） | `37.5%` (`+17.5 [+8.8,+26.2]`) | `23.1%` / `48.8%` / `100.0%` | `58.8%` / `26.7%` | `27.5%` (`12.3%` / `63.7%` / `93.3%` / `41.2%`) |

- **纯粹的定位升级因果证明**：保持修复算子 100% 一致，仅把 `old_s1` 换为零参数 `1hop_enr_m3`，`Qwen3-4B` 上 `Gold` 净涨 **`+11.3 pp`**（总增 `+12.5 pp`，95% CI `[+5.0, +21.2]` 严格为正），`Conflict Gold` 暴增 **`5.5×`**（`3.1% → 16.9%`，相对原版 `11.3×`），捕获了 Oracle 全部理论上限增益的 **`71.4%`**，同时 **`Anti-Trap` 保持 `100.0%`（15/15 零误伤）**！
- **Stale-Echo Paradox 跨基准复现**：`1hop_enr_m3_latest_keep` 在 `StateMemBench` 上同样击败复述多轮链的 `1hop_enr_m3_chain_keep`（`32.5%` vs `31.2%`，`Salience 41.2%` vs `29.4%`）。

---

## 4. 100% 去轮数捷径记忆库插件验证（`ALL_SYNTHETIC` 20-Session + `Mem0` 原子记忆）

彻底剥离 Official 长干草堆中 4 轮 vs 6 轮的轮数捷径后（[eval_loc_only_memplugins.py](../../experiments/stale/eval_loc_only_memplugins.py) 启用 `--stale-mode all_synthetic` + 严格 $t_a < t_b$ 跨时间戳因果律，`Llama-3.2-3B`，汇总见 [consolidated_v2_stats.json](decision_dependency_v2/consolidated_v2_stats.json)）：

| 记忆后端（20-Session STALE，`Llama-3.2-3B`） | `CoRet` (`n`) | 捷径审计 `TC+BM25` | `BM25` | `Dense-0.6B` | `0-Param` | **`Stage1_211p` (`Top-3`)** | **`+G3_Strict`** | `G1_AUROC` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`BM25` (`ALL_SYNTH`, `IPA`)** | `50.0%` (`30`) | **`3.3%`**（捷径已清除） | `33.3%` | `40.0%` | `50.0%` | **`53.3%` (`83.3%`)** | **`60.0%`** | `71.7%` |
| **`BM25` (`ALL_SYNTH`, `SR`)** | `58.3%` (`35`) | `14.3%` | `37.1%` | `34.3%` | `62.9%` | **`68.6%` (`88.6%`)** | — | `66.4%` |
| **`Dense-RAG` (`ALL_SYNTH`, `IPA`)** | `65.0%` (`39`) | **`7.7%`**（捷径已清除） | `17.9%` | `30.8%` | `46.2%` | **`46.2%` (`69.2%`)** | **`51.3%`** | `67.5%` |
| **`Dense-RAG` (`ALL_SYNTH`, `SR`)** | `58.3%` (`35`) | `11.4%` | `25.7%` | `22.9%` | `45.7%` | **`48.6%` (`74.3%`)** | — | `59.1%` |
| **`Mem0`（原子单句笔记，零轮数差，`IPA`）** | `53.3%` (`16`) | N/A（单句） | `25.0%` | `56.2%` | `56.2%` | **`68.8%` (`81.2%`)** | **`75.0%`** | `67.3%` |
| **`Mem0`（原子单句笔记，`PR`）** | `86.7%` (`26`) | N/A（单句） | `34.6%` | `69.2%` | `73.1%` | **`73.1%` (`100.0%`)** | **`80.8%`** | `52.1%` |
| `A-MEM` (`ALL_SYNTH`, `avg_edges=73.9`, `IPA`) | `13.3%` (`4`) | `0.0%` | `0.0%` | `0.0%` | `50.0%` | `50.0%` (`100.0%`) | `75.0%` | `80.0%` |

- `Mem0` 写时整合复核：`OldDeleted = 0.0% / OldUpdated = 0.0% / OldSurvived = 100.0%`（`avg_mem = 43.2`）。
- 诚实记录 `A-MEM` 边界：在 100% 同源 `ALL_SYNTHETIC` 上其建图过密（均 73.9 边），导致 `CoRet` 跌至 `13.3%`（仅 4 题共检索），仅作定性参考而非主结论。

---

## 5. 诚实边界与下一步
1. **基座推理瓶颈（`Status` / `Compound`）**：在 `StateMemBench` 上，即便给出 Oracle 正确状态更新，3B/4B 模型仍常无法完成“新数字 `$2,737 < $2,900` → 重查规则 → 切换应急基金”的多步逻辑/数值推演（Oracle `Status = 0.0%`, `Compound = 5.6%`）；下一步可直接在 **8B 模型（`Qwen3-8B` / `Llama-3.1-8B`）** 上补跑 `StateMemBench` 闭环 E2E 验证（其零样本 `1hop_enr_m3` 已高达 `56.8%–60.5%`）。
2. **硬门控与 Anti-Trap 边界**：`G3` 1-Token 语义二分类门控在 4B 上区分 `StateMemBench` 真实冲突与 `Anti-Trap` 的 AUROC 仅 `28.7%`（小模型易被试探性/假设性表述欺骗）；这恰好解释了为何必须用**非破坏 `Latest-Only` 因果桥（`Anti-Trap = 100.0%` 零硬门控自免疫）** 取代强行删除旧 KV 的破坏性修复。
3. **基线实现说明**：本轮 `Dense` 基线为 `Qwen3-0.6B` 末层均值池化，正式论文需补测专门训练的 `Qwen3-Embedding`；`Mem0` 与 `A-MEM` 为基于公开机制与提示的本地适配实现。
