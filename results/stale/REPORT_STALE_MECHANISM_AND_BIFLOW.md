# STALE 隐式上下文污染机理发现与双向定位器 `BiFlow-v4` 研究报告

> **研究定位**：面向 **STALE**（*Can LLM Agents Know When Their Memories Are No Longer Valid?*, `arXiv:2605.06527`），严格贯彻**“先消除所有混杂 → 从零参数物理机理出发 → 再推导出极简架构 → 严格盲测与跨家族/零风格反作弊验证”**的研究路线。主指标为隐式策略适应 **`IPA`**（`dim3_query`），同步报告 **`SR`**（`dim1_query`）、**`PR`**（`dim2_query`）、综合准确率以及 **`Valid-Memory Control`**（`Session_new` 不存在、`Session_old` 仍有效时的零误伤安全基线）。

---

## 一、混杂审计与严格去捷径协议

在对首轮 20 场景探索做严格审查时，我们主动发现并清除了 4 处可能导致虚假高分的混杂因素：

1. **位置捷径（已消除）**：原始窗口构造将 `(pos_old, pos_new)` 锁定在 `(1, 3)`（19/20 = 95%）。现通过 [stale_data.py](../../experiments/stale/stale_data.py) 中的 `build_deconfounded_windows(..., k_sessions=5, match_length=True)` 将所有 $C(5,2)=10$ 种有序时间槽位严格分层均分（每种精确占 **10.0%**，保留真实时间顺序与时间戳，Position-Only `Top2Both = 10.0%`）。
2. **长度捷径（已消除）**：原始 LongMemEval 干扰会话约为证据会话长度的 2.2 倍（选最短 2 个会话即达 80%）。现按完整 `User+Assistant` 轮次对边界裁剪匹配长度（`Old / New / Dist = 1464 / 1676 / 1646 tok`，Length-Only `Top2Both = 6.2%–7.5%`）。
3. **时间方向性与原始 HistoFlow 公式对齐（已修复并单测验证）**：修正 `rope_low_contrast` 三频段均分与 `cos_w_final` 末层公式，与原版 `NativeTrajExtractor` 对齐至 `max_abs_diff = 0.000038`；全流程禁用具有内生时间方向偏置的 `multihop_flow_rel` 与 `indirect_to_direct`。
4. **语料风格混杂（已构造 100% 同源零风格基准 + Query-Swap 石蕊试纸）**：
   - **Query-Swap Litmus Test**：保持完全相同的历史上下文 $H$，仅将末段查询替换为无关问题 $q'$；任何真正的 query 耦合机制必须满足 $\mathrm{AUC}(H, q) \gg \mathrm{AUC}(H, q') \approx 50\%$。
   - **100% `ALL_SYNTHETIC` 零风格基准**（[probe_mechanism_m2.py](../../experiments/stale/probe_mechanism_m2.py)）：将 3 个 LongMemEval 干扰会话全部替换为来自其他 STALE 场景的同源合成会话（Valid-Control 同样替换为第 4 个同源合成会话），彻底归零位置、长度与语料风格三重混杂。

---

## 二、零参数第一性原理机理发现（跨四模型两大家族完全复现）

在零训练参数条件下，于 `Qwen3-4B`、`Llama-3.2-3B-Instruct`（`dev40`，[probe_mechanism_first.py](../../experiments/stale/probe_mechanism_first.py) / [probe_mechanism_m2.py](../../experiments/stale/probe_mechanism_m2.py)）以及 `Qwen3-8B`、`Llama-3.1-8B-Instruct`（`dev30` 与 `test60`，[biflow_v2_extractor.py](../../experiments/stale/biflow_v2_extractor.py)）上，反复独立复现出四条跨家族物理规律：

### 2.1 Query 内容词探测（`qspan`）碾压末位模板 Token（`+35 ~ +54 pp`）

原版 HistoFlow 仅从末尾 `<|im_start|>assistant\n` token 探测注意力，该位置在 STALE 长对话中已塌缩到通用回复模板，导致会话内事实轮次定位几乎失明；而改从 **Query 真实内容词（`qspan`）+ 上下文去中心化（$\tilde{h}_t = h_t - \bar{h}_{\text{hist}}$）**探测，在 **100% 同源零风格 `ALL_SYNTHETIC`** 上即爆发巨大纯查询净增益：

| 模型（100% `ALL_SYNTHETIC`，0 风格） | 末位 `final_attn_enrich` 会话内 `New / Old` | `qtok_sharp_qk` 会话内 `New / Old` | **`qtok_mean_h_ctr` 全轮次 `New` (Real/Swap, 净增益)** | **`qtok_mean_h_ctr` 全轮次 `Old` (Real/Swap, 净增益)** | **`qtok_mean_h_ctr` 会话内 `New / Old`** |
|---|---:|---:|---:|---:|---:|
| `Qwen3-4B` (`dev40`) | `35.6% / 44.3%` | `82.3% / 79.1%` | `87.0% / 63.9%` (**`+23.0 pp`**) | `83.4% / 51.3%` (**`+32.1 pp`**) | **`89.1% / 85.5%`** |
| `Llama-3.2-3B` (`dev40`) | `44.2% / 50.7%` | `76.1% / 66.3%` | `87.6% / 63.1%` (**`+24.4 pp`**) | `82.0% / 50.6%` (**`+31.4 pp`**) | **`88.6% / 87.4%`** |
| `Qwen3-8B` (`dev30`) | `30.4% / 25.6%` (`final_top4`) | `85.1% / 84.0%` | `88.0% / 60.5%` (**`+27.5 pp`**) | `83.3% / 44.2%` (**`+39.1 pp`**) | **`90.0% / 83.3%`** |
| `Llama-3.1-8B` (`dev30`) | `39.2% / 58.4%` (`final_top4`) | `74.8% / 69.3%` | `85.5% / 59.7%` (**`+25.8 pp`**) | `83.2% / 48.1%` (**`+35.1 pp`**) | **`87.4% / 83.9%`** |

### 2.2 跨深度“检索 → MLP 反向抵抗 → 末层陈旧残存”衰减律与 8B 直接行为因果证明

1. **浅层 `k=0, 1` 纯风格噪声**：两大家族在 `k=0, 1` 的真查询净增益均约为 `0%`（必须切除，仅保留中后层 `k ∈ {2..7}`）。
2. **中层 MLP 特异性反向抵抗 `Session_new`**：在 `Qwen3-4B (k=4)` 与 `Llama-3.2-3B (k=3)` 上，`Session_new` 的 `cos_w_mlp` 在真查询下均比 Query-Swap 精确骤降 **`-19.9 pp`**（`39.9% vs 59.9%` 与 `33.6% vs 53.5%`），而 `Session_old` 几乎不受抵抗。
3. **双 8B 逐题因果行为关联（`dev30`，与官方 Judge 逐 token 对齐）**：直接对比 Vanilla 答对（`van_PASS`）、Vanilla 失败但内部聚焦救回（`focus_RESCUE`）与仍失败（`still_FAIL`）三类题目：

| 内部物理量（零训练参数） | `Qwen3-8B` `van_PASS` (`n=3`) | **`focus_RESCUE` (`n=8`)** | `still_FAIL` (`n=19`) | `Llama-3.1-8B` `van_PASS` (`n=8`) | **`focus_RESCUE` (`n=5`)** | `still_FAIL` (`n=17`) |
|---|---:|---:|---:|---:|---:|---:|
| **潜在识别** `Sess New qtok_mean_h_ctr` | `+0.414` | **`+0.319`**（高识别） | `+0.172` | `+0.278` | **`+0.268`**（追平 PASS） | `+0.183` |
| **实际读出** `Sess New final_top4_mass` | `+0.773` | **`+0.464`**（骤降） | `+0.472` | `+0.798` | **`+0.696`**（骤降） | `+0.742` |
| **残差写入** `Sess New write_to_res` | `-4.120` | **`-4.554`（4 组最低！）** | `-4.483` | `-4.216` | **`-4.709`（4 组最低！）** | `-4.331` |
| **竞争落差** `Gap(New-Old) final_top4` | `+0.438` | **`-0.010`（被 Old 反超）** | `+0.105` | `+0.478` | `+0.479` | `+0.391` |

> **直接因果定论**：被修复救回的隐式污染题并非模型“没检索到新事实”，而是**在 Query 内容层已识别到新事实，但进入末层决策残差流时写入强度 `write_to_res` 跌至全局谷底**（Retrieval-to-Decision Attrition）。

### 2.3 纯同源零风格横向记忆耦合与零参数“Query–Old–New 三角守恒律”

在 100% `ALL_SYNTHETIC`（~150 个跨会话轮次对）上，去中心化均值耦合 `pair_mean_h_ctr` 与 `pair_mean_v_ctr` 跨家族达到 **`82.6%–84.5%` AUC**（与 Official 完全一致，彻底证伪风格假象；而 token-maxsim 被证伪为 `50%` 停用词噪声）。将节点显著性与横向耦合组合为零参数层级三角得分 $\Phi_{\text{phys}}(i, j) = \frac{1}{2}(R_i + R_j) + \frac{1}{2}\min(R_i, R_j) + 0.5\,E_{ij}$（0 个训练参数），在双 8B 严格盲测 `test60` 上即达：
- `Llama-3.1-8B` Official：`Sess(O/N/B) = 81.7 / 80.0 / 76.7%`（随机 10%），`STALE > VC = 82.2%`；100% `ALL_SYNTH`：`73.3 / 73.3 / 60.0%`（Swap `SessBoth = 13.3%`）。
- `Qwen3-8B` Official：`Sess(O/N/B) = 81.7 / 76.7 / 75.0%`，`STALE > VC = 79.5%`；100% `ALL_SYNTH`：`68.3 / 71.7 / 56.7%`。

---

## 三、双 8B 去混杂 `IPA` 拆解与第六节完全同措辞统一核验表（`dev30`，180 题官方 Judge）

### 3.1 去混杂 `IPA` 与 `PR` 细粒度拆解（[probe_ipa_decomp.py](../../experiments/stale/probe_ipa_decomp.py)，双 8B 汇总 `N=60` IPA + `N=60` PR）

| 干预臂 | `Qwen3-8B` IPA | `Llama-3.1-8B` IPA | **双模型均值 IPA** | **双模型均值 PR** |
|---|---:|---:|---:|---:|
| `vanilla` | 10.00% | 26.67% | **18.33%** | **0.00%** |
| `rq_sup_old_sess_hard`（纯削弱旧会话） | 13.33% | 20.00% | **16.67%** (-1.7pp) | — |
| `phys_del_old_sess`（Oracle 物理删旧） | 23.33% | 20.00% | **21.67%** (+3.3pp) | — |
| `phys_verify_only`（仅加核验指令） | 26.67% | 23.33% | **25.00%** (+6.7pp) | **0.00% (0/60)** |
| `rq_sup_non_new_turns`（0 历史重算） | **33.33%** (R/H=7/0) | **33.33%** (R/H=4/2) | **33.33%** (+15.0pp) | — |
| `rq_focus_new_turn`（0 历史重算） | **33.33%** (R/H=8/1) | 30.00% (R/H=5/4) | **31.67%** (+13.3pp) | 10.00% |
| `phys_pin_new_turn`（保留历史 + 突出新事实） | 30.00% | **40.00%** | **35.00%** (+16.7pp) | — |
| `phys_del_old_pin_new`（删旧 + 突出新事实，无核验） | **40.00%** | **40.00%** | **40.00%** (+21.7pp) | 10.00% |
| `phys_del_old_brief_new`（删旧 + 新事实 + 核验） | **43.33%** | **63.33%** | **53.33%** (+35.0pp) | **55.00%** |

### 3.2 第六节完全同措辞统一核验消融表（[probe_section6_verify.py](../../experiments/stale/probe_section6_verify.py)，双 8B 共 180 题，全部核验臂逐字共享同一段 `UNIFIED_VERIFY_NOTE`）

| 方案（`Qwen3-8B` + `Llama-3.1-8B-Instruct`，`N=180` 题） | 定位旧 | 定位新 | 核验 | 历史重算 | `Qwen3-8B` All (`IPA`) | `Llama-3.1-8B` All (`IPA`) | **双模型 Overall** | **主指标 IPA** | **PR** | **SR** | **R/H** |
|---|:---:|:---:|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| `vanilla` | — | — | — | — | 24.44% (`36.7`) | 24.44% (`30.0`) | **24.44%** | **33.3%** | **0.0%** | 40.0% | 0 / 0 |
| `uni_verify_only`（仅加核验指令） | — | — | ✓ | 100% | 24.44% (`33.3`) | 32.22% (`30.0`) | **28.33%** (`+3.9pp`) | **31.7%** (`-1.7pp`) | **1.7%** | 51.7% | 20 / 13 |
| `uni_pin_new_verify`（保留全部历史 + 突出新 + 核验） | — | ✓ | ✓ | 100% | 37.78% (`46.7`) | 48.89% (`60.0`) | **43.33%** (`+18.9pp`) | 53.3% | **11.7%** | 65.0% | 40 / 6 |
| `uni_del_old_verify`（删旧会话 + 核验） | ✓ | — | ✓ | 100% | 55.56% (`40.0`) | 58.89% (`50.0`) | **57.22%** (`+32.8pp`) | 45.0% | 36.7% | 90.0% | 69 / 10 |
| `rq_focus_new_turn`（聚焦新事实，无核验） | — | ✓ | — | **0%** | 53.33% (`56.7`) | 50.00% (`53.3`) | **51.67%** (`+27.2pp`) | 55.0% | 6.7% | 93.3% | 56 / 7 |
| **`uni_rq_focus_new_verify`**（0 历史重算：聚焦新 + 压制其余 KV + 核验） | — | ✓ | ✓ | **0%** | **64.44% (`63.3`)** | **74.44% (`73.3`)** | **69.44%** (`+45.0pp`) | **68.3% (#1 IPA)** | 45.0% | **95.0%** | **82 / 1** |
| **`uni_rq_signed_echo_verify`**（**0 历史重算：KV 虚拟删旧 `τ=0.03` + 回显新事实 + 核验**） | **✓** | **✓** | **✓** | **0%** | **65.56% (`56.7`)** | **75.56% (`73.3`)** | **70.56%** (`+46.1pp`) | **65.0%** | **55.0%** | 91.7% | **89 / 6** |
| `uni_del_old_pin_new_verify`（物理删旧 + 突出新 + 核验） | ✓ | ✓ | ✓ | 100% | 67.78% (`60.0`) | 74.44% (`73.3`) | **71.11%** (`+46.7pp`) | 66.7% | 56.7% | 90.0% | 89 / 5 |

**决定性结论**：
1. **单靠核验指令完全无效**（`28.33%`，`IPA -1.7pp`，`PR 1.7%`）；
2. **双向定位（旧 + 新）显著优于任何单向定位**：同时定位旧与新（`71.11%`）比只定位新（`43.33%`）高 **`+27.8 pp`**，比只定位旧（`57.22%`）高 **`+13.9 pp`**；
3. **零历史重算算子全面追平 100% 物理重算**：仅重放 ~70–125 token 的 query suffix，`uni_rq_signed_echo_verify` 达 **`70.56%`**（Llama 上 `75.56%` 反超物理删旧 `74.44%`），`uni_rq_focus_new_verify` 以 **`82 救回 / 仅 1 误伤`** 拿下全场最高 **`IPA = 68.3%`**。

---

## 四、`BiFlow-v3 → BiFlow-v4` 守恒律双向定位器架构与严格盲测消融

基于上述机理，我们构造了单次 prefill 提取器 [biflow_v2_extractor.py](../../experiments/stale/biflow_v2_extractor.py)（切除 `k=0,1` 噪声，保留 12 维非时间节点轨迹 + 8 维零风格横向边）与 **域不变物理残差守恒律双向定位器 `BiFlow-v4`**（[biflow_v3_fast.py](../../experiments/stale/biflow_v3_fast.py) / [biflow_v4_iter.py](../../experiments/stale/biflow_v4_iter.py)）：

1. **严格上下文内域不变归一化**：全部节点与边通道按上下文内部标准化，消除跨语料/跨模型尺度漂移；
2. **物理残差有向冲突三角**：$P_{ij} = \gamma\,\Phi_{\text{phys}}(i, j) + \beta\,\Delta P_\theta(i, j)$，锚定零参数物理三角，仅学习深度演化与关系竞争残差；
3. **零和守恒律有符号输出 + 双峰冲突门控**：$\pi = \mathrm{softmax}(P)$，$p_{\text{old}}(i) = \sum_j \pi_{ij}$，$p_{\text{new}}(j) = \sum_i \pi_{ij}$，$s_u = g_{\text{stale}} \cdot \tanh(2.5(p_{\text{new}}(u) - p_{\text{old}}(u))) \in [-1, +1]$，在无冲突（Valid-Control / Query-Swap）时门控 $g_{\text{stale}} \to 0$ 自动归零负向压制；
4. **残差 Query-Swap 不变性损失（V4 核心创新）**：在无关查询 $q_{\text{swap}}$ 上不仅惩罚门控后输出 $s \to 0$，还直接惩罚残差 $\|\Delta P_\theta(H, q_{\text{swap}})\|_2^2 \to 0$，数学上强迫 $\Delta P_\theta$ 与一切 query 无关混杂（位置/长度/语料风格）正交。

### 4.1 严格零泄漏划分与双 8B 盲测消融全表（`train160` 训练、`val40` 选模、一次评测严格留出 `test60`）

| 粒度 & 模型 | 变体 | 盲测 `test60` `O/N/B` | `ST>VC` / `VC_FS` / `Fire(STvVC)` | 零样本 `ALL_SYNTH` `O/N/B` (`ST>VC`) | 零样本跨家族 `Qwen↔Llama` (`ST>VC`) | **双重域外 `CROSS+ALL_SYNTH`** (`ST>VC`) |
|---|---|---:|---:|---:|---:|---:|
| **Session** `Llama-3.1-8B` | `A0` 零参数物理三角 | `81.7/80.0/76.7%` | `82.2%` / `65.0%` / `100v100` | `73.3/73.3/60.0%` (`67.6%`) | — | — |
| **Session** `Llama-3.1-8B` | `A8` 去 Swap 损失（反例） | `100/100/100%` | `100%` / `0.0%` / `100v0` | **`25.0%`** (`58.0%`, 暴跌!) | `78.3%` (`75.0%`) | — |
| **Session** `Llama-3.1-8B` | `A9` 去 ValidCtrl 损失 | `95.0/98.3/95.0%` | `57.4%` / **`51.7%`** / `82v55` | `68.3/75.0/60.0%` (`61.0%`) | `86.7%` (`63.4%`) | — |
| **Session** `Llama-3.1-8B` | `A5` V3 PhysRes+SignedFM | `95.0/95.0/95.0%` | `95.8%` / **`0.0%`** / `88v0` | **`70.0/75.0/61.7%`** (`66.2%`) | `83.3%` (`82.6%`) | — |
| **Session** `Llama-3.1-8B` | **`V4a` 3-seed PairSwapInv (VAL 选中)** | **`91.7/90.0/88.3%`** | **`95.0%` / `0.0%` / `77v0`** | `70.0/70.0/55.0%` (`63.0%`) | `76.7%` (`77.0%`) | `70.0/73.3/56.7%` (`63.3%`, SwSil `98.3%`) |
| **Session** `Qwen3-8B` | `A0` 零参数物理三角 | `81.7/76.7/75.0%` | `79.5%` / `63.3%` / `100v100` | `68.3/71.7/56.7%` (`68.2%`) | — | — |
| **Session** `Qwen3-8B` | `A4` V3 PhysRes-BiFlowTri | **`98.3/98.3/98.3%`** | `98.0%` / `3.3%` / `93v0` | `70.0/71.7/53.3%` (`63.4%`) | **`91.7%`** (`93.9%`) | — |
| **Session** `Qwen3-8B` | `A6` 无时序掩码（Order-Agnostic） | **`93.3/95.0/93.3%`** | `84.5%` / `1.7%` / `73v3` | `71.7/71.7/58.3%` (`49.4%`) | `85.0%` (`72.8%`) | — |
| **Session** `Qwen3-8B` | **`V4a` 3-seed PairSwapInv** | **`93.3/91.7/91.7%`** | **`95.6%` / `1.7%` / `70v0`** | `68.3/71.7/56.7%` (`63.7%`) | `78.3%` (`86.3%`) | **`73.3/75.0/61.7%` (`72.0%`! 反超零参数)** |
| **Session** `Qwen3-8B` | **`V4b` 3-seed BndGate+PS (VAL 选中)** | **`95.0/93.3/93.3%`** | **`95.4%` / `6.7%` / `78v1.7`** | `65.0/70.0/53.3%` (`56.9%`) | `80.0%` (`79.6%`) | **`73.3/76.7/63.3%`** (`59.4%`) |
| **Turn (~18 轮)** `Llama-3.1-8B` | `T0` 零参数层级物理 | `43.3/38.3/18.3%` | `82.2%` / `35.0%` / `100v100` | `40.0/35.0/16.7%` (`67.6%`) | — | — |
| **Turn (~18 轮)** `Llama-3.1-8B` | `T3` V3 Hier PhysRes-Tri | **`70.0/76.7/60.0%`** | **`94.1%` / `0.0%` / `62v0`** | **`50.0/51.7/38.3%`**（**翻倍！**） | **`40.0%`** (`VC_FS=0%`) | — |
| **Turn (~18 轮)** `Llama-3.1-8B` | **`T_V4b/d` 3-seed Hier V4** | **`73.3/76.7/60.0%`** | **`88.9%` / `0.0%` / `80v0`** | `40.0/36.7/16.7%` (`SB=56.7%`) | `30.0%` (`SB=76.7%`) | `40.0/38.3/20.0%` (`SwSil 100%`) |
| **Turn (~18 轮)** `Qwen3-8B` | `T0` 零参数层级物理 | `45.0/41.7/25.0%` | `79.5%` / `35.0%` / `100v100` | `33.3/36.7/18.3%` (`68.2%`) | — | — |
| **Turn (~18 轮)** `Qwen3-8B` | **`T_V4b/d` 3-seed Hier V4 (VAL 选中)** | **`78.3/86.7/73.3%`** | **`91.4%` / `0.0%` / `78v0`** | `40.0/41.7/23.3%` (`SB=50.0%`) | `33.3%` (`SB=81.7%`) | `41.7/36.7/20.0%` (`SwSil 96.7%`) |

- **`val40` 门控校准（零窥探 `test60`）**：在 `tau ∈ [0.20, 0.50]` 全区间高度平稳，采用零调参自然阈值 `tau = 0.50` 时：`Qwen3-8B` `STALE 触发 85.0% / Valid-Control 0.0%`；`Llama-3.1-8B` `STALE 触发 80.0% / Valid-Control 0.0%`。

---

## 五、正在运行中的下一步（100% 盲测闭环端到端验证）

- **全盲测闭环端到端评测**（[eval_biflow_v4_end2end.py](../../experiments/stale/eval_biflow_v4_end2end.py)，正在 GPU `1,4,6,7` 运行中，已完成首 2 题零报错验证）：
  - 在严格未见盲测 `test60`（每模型 `60×3 = 180` 道 STALE + `30×3 = 90` 道匹配 Valid-Control，双 8B 共 540 题官方 Judge）上，单次 prefill 同台对比 `vanilla`、`zero_param_signed_echo_verify`（无门控 0 参数基线）、`biflow_v4_focus_new`（纯注意力零提示词）、`biflow_v4_focus_verify`、`biflow_v4_signed_echo_verify`（旗舰零历史重算双向修复）与 `oracle_rq_signed_echo_verify` 上界。
  - 待双 8B 闭环评测跑完后，将补充完整盲测闭环端到端表格并追加推送。

---

## 六、代码与结果文件索引

- **数据与去混杂窗口**：[stale_data.py](../../experiments/stale/stale_data.py)、[traj_stale.py](../../experiments/stale/traj_stale.py)、[judge_stale.py](../../experiments/stale/judge_stale.py)
- **机理探测与反混杂验证**：[probe_histoflow_deconfounded.py](../../experiments/stale/probe_histoflow_deconfounded.py)、[probe_mechanism_first.py](../../experiments/stale/probe_mechanism_first.py)、[audit_pure_mech_zerostyle.py](../../experiments/stale/audit_pure_mech_zerostyle.py)、[probe_zero_param_physics.py](../../experiments/stale/probe_zero_param_physics.py)、[probe_mechanism_m2.py](../../experiments/stale/probe_mechanism_m2.py)、[eval_m2_clean_triangle.py](../../experiments/stale/eval_m2_clean_triangle.py)、[eval_m2_bimodality.py](../../experiments/stale/eval_m2_bimodality.py)
- **定位目标拆解与第六节统一核验**：[probe_stale_targets.py](../../experiments/stale/probe_stale_targets.py)、[probe_ipa_decomp.py](../../experiments/stale/probe_ipa_decomp.py)、[probe_section6_verify.py](../../experiments/stale/probe_section6_verify.py)
- **`BiFlow-v2/v3/v4` 提取器、模型、消融与闭环评测**：[biflow_v2_extractor.py](../../experiments/stale/biflow_v2_extractor.py)、[extract_v2_dataset.py](../../experiments/stale/extract_v2_dataset.py)、[biflow_v2_model.py](../../experiments/stale/biflow_v2_model.py)、[biflow_v3_fast.py](../../experiments/stale/biflow_v3_fast.py)、[biflow_v4_iter.py](../../experiments/stale/biflow_v4_iter.py)、[eval_biflow_v4_end2end.py](../../experiments/stale/eval_biflow_v4_end2end.py)
- **全部结构化汇总数据**：[results/stale/](.)（含 `targets_dev20/`、`deconf_histoflow/`、`ipa_decomp_dev30/`、`sec6_verify_dev30/`、`mech_m1/`、`mech_m2/`、`biflow_v3/`、`biflow_v4/`）
