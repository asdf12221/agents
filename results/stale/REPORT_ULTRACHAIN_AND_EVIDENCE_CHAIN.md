# UltraChain：0 训练参数、无会话标签的证据链定位（4 场景，Llama-3.2-3B + Qwen3-4B）

日期：2027-01-01　分支：`exp/thermoloop-v3`
脚本：[lab_ultrametric_v3.py](../../experiments/stale/lab_ultrametric_v3.py)、[lab_ultrametric_v4.py](../../experiments/stale/lab_ultrametric_v4.py)、[unified_ultra_locator.py](../../experiments/stale/unified_ultra_locator.py)、[eval_evidence_chain_4regime.py](../../experiments/stale/eval_evidence_chain_4regime.py)、[eval_statemem_e2e_evidence_chain.py](../../experiments/stale/eval_statemem_e2e_evidence_chain.py)、[eval_stale_samesess_e2e.py](../../experiments/stale/eval_stale_samesess_e2e.py)
原始 JSON：[ultrachain_e2e_v1/](ultrachain_e2e_v1/)

## 1. 要回答的问题
1. 同一套公式能否在 StateMemBench（S=18）和 STALE（S=5）上都不掉点？旧 M3 在 STALE 上倒扣 10–11 pp。
2. 污染和更新落在同一个 session（S=1）时怎么办？所有 Session-Top1 方法在此恒为 0%。
3. 能否去掉跨模型训练的 DualView 350p？

## 2. 机理发现（均可复核）
- **RoPE 距离偏置**：相邻轮（lag=1）的 M3 与 HV 天然偏高。去偏前，真更新 vs 同块邻轮闲聊的 AUROC 为 10–19%（完全反转）；去偏后为 87–94%。
- **超度量重入量** `Δ(j,i) = HV(j,i) − min_{t∈(i,j]} HV(t,t−1)`：lag=1 恒为 0，未断开的同段对话内为负，对全局风格偏置不变。Same-Session S=1 上，真更新 vs 同块 lag=1..4 的 AUROC 为 97.5–100%（Llama）、99.2–100%（Qwen）。
- **S=5 的 M3 虚跳根因**：旧方法在锚点之后只剩 1–3 个会话上做相对 z-score。改为“相对 z 选候选 + 无量纲物理门控（HV≥0.24, Δ≥0.40, M3>0）”后，STALE Official 的倒扣回到 0。

## 3. 定位结果（0 参数，N 见各表）
### 3.1 StateMemBench set_a（N=190）Both+Lat / Lat-in-pair
| 方法 | Llama-3.2-3B | Qwen3-4B |
|---|---:|---:|
| DualView 350p raw | 15.3 | 13.2 |
| DualView 350p + 旧 M3 | 48.9 | 55.3 |
| 0 参数 会话版 `S2_0p_UltraGate` | **56.8** | 51.1 |
| 0 参数 扁平版（0 会话标签）`F2_Hero` | 53.2 | 50.0 |

注意：Qwen3-4B 上 DualView 350p + 旧 M3（55.3）高于 0 参数会话版（51.1）。0 参数在 Qwen3-4B 上并未全面胜出，此前“0 参数全面登顶”的结论仅在 2×2 实验的 4 模型均值上成立，不能外推到每个模型。

### 3.2 STALE（N=60×2，TurnNew / SessBoth）
| 方法 | Official 3B | Official 4B | ALL_SYNTH 3B | ALL_SYNTH 4B |
|---|---:|---:|---:|---:|
| DualView 350p raw | 71.7 / 78.3 | 73.3 / 85.0 | 66.7 / 63.3 | 63.3 / 60.0 |
| 0 参数 会话版 + 旧 M3 | 35.0 / 66.7 | 35.0 / 66.7 | 33.3 / 61.7 | 31.7 / 51.7 |
| 0 参数 会话版 + UltraGate | 41.7 / 70.0 | 45.0 / 71.7 | 45.0 / 63.3 | 38.3 / 55.0 |
| 0 参数 扁平版 `F2_Hero` | 35.0 / 53.3 | 35.0 / 53.3 | 31.7 / 46.7 | 36.7 / 50.0 |

诚实结论：STALE 上训练过的 DualView 350p 仍明显更好（TurnNew 高 20+ pp）。0 参数方法只是消除了旧 M3 的倒扣，并未追平训练版。

### 3.3 Same-Session S=1（N=60；会话版恒为 0）
扁平版：TurnNew 35–38%，SessBoth（按原始块还原）35–47%。这是方法能运行的证明，绝对数值不高。

### 3.4 同预算证据链（StateMemBench，Lat / Rule+Lat / F1）
| 方法（K 为返回会话数） | Llama-3B | Qwen-4B |
|---|---:|---:|
| BM25 Top-4 | 25.3 / 23.7 / 56.8 | 25.3 / 23.7 / 56.8 |
| QueryRel Top-4 | 44.2 / 43.7 / 68.9 | 42.6 / 40.5 / 67.1 |
| 0 参数 PairOnly（K=2） | 62.6 / 0.5 / 56.4 | 60.0 / 0.0 / 54.5 |
| 0 参数 D3Chain Top-4 | 70.0 / 55.8 / 71.6 | 67.9 / 58.4 / 71.0 |
| 0 参数 FlatChain Top-4（无会话） | 68.9 / 52.1 / 70.2 | 68.9 / 53.7 / 71.4 |

PairOnly 的 Rule+Lat 接近 0 是指标定义使然（2 节点对难以同时含最早规则与末次更新），不是方法失效。

## 4. 闭环端到端（StateMemBench，N=80 分层样本，官方闭集 Qwen3-8B 裁判，Gold%）
| 臂 | Llama-3B | Qwen-4B |
|---|---:|---:|
| vanilla | 21.2 | 20.0 |
| BM25 Top-4 chain | 25.0 (+3.8 [−2.5,+10.0]) | 25.0 (+5.0 [−1.2,+11.2]) |
| QueryRel Top-4 chain | 21.2 (+0.0 [−6.2,+6.2]) | 27.5 (+7.5 [+1.2,+15.0]) |
| D3 pair latest-only | 23.8 (+2.5 [−2.5,+8.8]) | 30.0 (+10.0 [+2.5,+18.8]) |
| D3Chain full | 25.0 (+3.8 [−2.5,+10.0]) | 31.2 (+11.2 [+3.8,+18.8]) |
| FlatChain latest-only（无会话） | 22.5 (+1.2 [−3.8,+7.5]) | 33.8 (+13.8 [+5.0,+22.5]) |
| FlatChain Top-4（无会话） | 26.2 (+5.0 [−1.2,+12.5]) | **35.0 (+15.0 [+6.2,+23.8])** |
| Oracle full chain | 30.0 (+8.8 [+2.5,+16.2]) | 31.2 (+11.2 [+3.8,+18.8]) |

要点与局限：
- Qwen3-4B：FlatChain Top-4 相对 vanilla 的 95% CI 严格为正；Anti-Trap 保持 100%（15/15）。
- Llama-3.2-3B：所有 0 参数臂的 CI 均跨 0，**未取得显著提升**；Oracle 也仅 +8.8 pp，说明该模型的修复上限本身有限。
- Qwen-4B 上 FlatChain 高于 Oracle（35.0 vs 31.2），差值在 N=80 下不显著，只能说明“Oracle 链不一定是最优提示”，不能说方法超过上限。
- 臂间比较均为同一批 80 题；未对多臂做多重比较校正。

## 5. 尚未完成 / 不能下的结论
- Same-Session S=1 的闭环 E2E（Llama-3B，60 题 + 30 对照，Qwen3-8B 独立裁判）仍在跑，结果待补。
- 尚未在 8B 模型上验证；未验证 set_b（38 会话）。
- 公式中的阈值（0.24、0.40、0.26、1.35、1.95 等）是在这 4 个场景上手工选定的，并非严格“零超参”；应按“少量固定常数、跨 4 场景共用”表述，并另用留出集或第三模型家族验证。
- 以上定位表中 `F*` 的细化步骤/阈值版本较多，是在同一批数据上迭代得到，存在对这些数据集的选择偏差。
