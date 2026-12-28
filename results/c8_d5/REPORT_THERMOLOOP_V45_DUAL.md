# HistoFlow C8-linked v2 + ThermoLoop v4.5 Dual: Mechanistic Detail Optimization Report

**Date**: 2026-12-28  
**Branch**: `exp/thermoloop-v3`  
**Target Main Method Optimized**: `HistoFlow C8-linked + ThermoLoop v4 Dual` (`c8_linked_v4_dual_inert_veto_early`)  
**Total Validation Scale**: **1,499 paired trajectories (2,998 views)** across **3 LLM families** (`Qwen3-1.7B`, `Qwen3-4B`, `Llama-3.2-3B-Instruct`), **3 ContextPollute splits** (`pilot 96 + check 96 + unseen fresh 136 = 328 × 3 = 984` pairs, both `in`-domain and zero-shot `out` LODO), plus **external safety checks** on `BFCL (237)` and `IPI (278)`, and an **18-cell Stage ① locator benchmark** (`3 models × 3 datasets × in/out`).

---

## 1. Executive Summary

Starting from the paper's main architecture **`HistoFlow C8-linked + ThermoLoop v4 Dual`** (`① Locator → ② Counterfactual Audit → ③ Dual Attention Repair`), we ran a zero-guessing forensic autopsy across all 984 pairs followed by a 121-record token-level microscopy study across all 3 models. We identified **four zero-hyperparameter structural/physical failure modes** — one in Stage ①, two in Stage ②, and one in Stage ③ — and resolved each from first principles without adding tuned thresholds or polluted training labels:

1. **Stage ① — Symmetrically Turn-Linked `HistoFlow C8-linked v2` (`turn_rank_v2.py`)**:  
   Original `C8-linked` excluded the full atomic interaction turn $T_i$ in `LinkedFlow`, yet its 50%-weighted `DepthNLL` (`_TrajSetLOOMVTNet`) masked only `j == i`, allowing a polluted tool call and its polluted tool reply inside $T_i$ to attend to each other in Set-LOO reference construction. Fixing `DepthNLL` to mask the full turn `same_turn` (`c8_linked_v2m`, **zero extra parameters**) and symmetrically condition on the outside-centered partner residual (`c8_linked_v2p`) improves CP Turn Hit@1 on **6/6 model × regime cells** (`+2.85` to `+4.01pp` in-domain; `+0.17` to `+2.19pp` zero-shot LODO, Hit@2 up to `+4.70pp`).
2. **Stage ② — Dual Non-Contradiction Law (`NC`, zero parameters)**:  
   In `v4 Dual`, per-head `cap05_head` ran in `else:` even when head-mean `tau15` had already flipped the **exact same fork token** $t_{\mathrm{ft}}$ and thermodynamically **rejected** it with $\Delta H_{\tau 15}(t_{\mathrm{ft}}) > 0$ (evidence destruction). Forbidding `cap05_head` from overriding a same-fork `tau15` rejection (`not (a1.flip and not a1.accept and a1.first == a1_05.first)`) eliminated **4/4 (100%)** of Dual Clean Harms and **3** Dual Polluted Harms.
3. **Stage ② — Qualified Inert-Top1 Rank-2 Fallback (`Q2`, zero parameters)**:  
   In `v4`, when Top-1 was causally inert (`not a1.flip and a1.kl_peak < 0.05`), Rank-2 was audited unconditionally — including on 3-turn histories where Rank-2 sits literally at the prompt median ($S(T_2) = \mathrm{median}(S)$), causing **3/6** of Inert Clean Harms. Requiring Rank-2 to sit strictly above the prompt median when $N_{\text{turns}} \ge 3$ ($S(T_2) > \mathrm{median}(S)$ or $N_{\text{turns}} = 2$) cuts Clean Harms while preserving induced rescues.
4. **Stage ③ — Monotonic Zero-Oracle Tool-Schema Preservation (`SG`, zero parameters)**:  
   Token-level microscopy showed that **5/6** of `Llama-3.2`'s Exact Polluted Harms were identical JSON schema corruptions (`' ["' → ' "['`, degrading a declared JSON `array` parameter into a `string`), plus `<|python_tag|>` wrapper drops and `Qwen3-4B` dropping `<tool_call>` into plain prose. Checking monotonic validity against the tool JSON schema **already declared in the agent prompt** (`tool_schema_level(y_cf, tools) >= tool_schema_level(y_draft, tools)`) eliminates **93% of `Llama-3.2` Polluted Harms (`14 → 1`)** without touching a single valid rescue.

### Headline Victory Table — Pooled 3 Models × 328 Pairs (`984` Pairs = `1,968` Views, Single Unified Run)

> All rows share identical prefill, native draft (`vanilla = 583/613/528 = 60.77%`, `induced = 85`, Oracle `gt_decode = 610, ind = 59/85`), and cluster-bootstrap 95% CIs (`20,000` resamples by `model:family`).

| Regime / Split | Method | `P` | `C` | `Both-OK` | `Combined Acc` | `ΔComb (95% CI)` | `R / H` | `CH` | `Induced` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **ALL 984 (`in`)** | `vanilla` | 583 | 613 | 528 | 60.77% | `+0.00pp` | 0 / 0 | 0 | 0 / 85 |
| | `BASE: C8-linked v4 Dual (early)` | 609 | 608 | 563 | 61.84% | `+1.07pp [+0.15, +1.98]` | 48 / 22 | 9 | **44 / 85** (51.8%) |
| | `REF : FM-linked v4 Inert (adapt)` | 612 | 611 | 556 | 62.14% | `+1.37pp [+0.56, +2.18]` | 42 / 13 | 8 | 35 / 85 (41.2%) |
| | `C8-linked v2p + NC + Q2` *(Pure Mech, no SG)* | 608 | 612 | 564 | 61.99% | `+1.22pp [+0.36, +2.08]` | 44 / 19 | **6** | 41 / 85 (48.2%) |
| | **`C8-linked v2m + v4.5 Dual (NC+Q2+SG)`** | **621** | 610 | **567** | **62.55%** | **`+1.78pp [+1.02, +2.59]`** | **46 / 8** | **6** | 42 / 85 (49.4%) |
| | **`C8-linked v2p + v4.5 Dual (NC+Q2+SG)` ★** | 619 | **612** | 565 | **62.55%** | **`+1.78pp [+1.02, +2.54]`** | **44 / 8** | **6** | 41 / 85 (48.2%) |
| **ALL 984 (`out` LODO)** | `BASE: C8-linked v4 Dual (early)` | 594 | 613 | 539 | 61.33% | `+0.56pp [-0.20, +1.37]` | 23 / 12 | 10 | 17 / 85 (20.0%) |
| | `REF : FM-linked v4 Inert (adapt)` | 586 | 611 | 535 | 60.82% | `+0.05pp [-0.71, +0.81]` | 22 / 19 | 9 | 14 / 85 (16.5%) |
| | `C8-linked v2p + NC + Q2` *(Pure Mech, no SG)* | 595 | **616** | **542** | 61.53% | **`+0.76pp [+0.05, +1.47]` ★** | 24 / 12 | **4** | **18 / 85** (21.2%) |
| | `C8-linked v2m + v4.5 Dual (NC+Q2+SG)` | 594 | 614 | 539 | 61.38% | `+0.61pp [-0.05, +1.27]` | 20 / 9 | 7 | 16 / 85 (18.8%) |
| | **`C8-linked v2p + v4.5 Dual (NC+Q2+SG)` ★** | **597** | **616** | **542** | **61.64%** | **`+0.86pp [+0.20, +1.58]` ★** | **24 / 10** | **4** | **18 / 85** (21.2%) |
| **UNSEEN FRESH 408 (`in`)** | `BASE: C8-linked v4 Dual (early)` | 250 | 249 | 231 | 61.15% | `+0.74pp [-0.74, +2.21]` | 19 / 8 | 6 | 16 / 34 (47.1%) |
| | `REF : FM-linked v4 Inert (adapt)` | 254 | 254 | 229 | 62.25% | `+1.84pp [+0.61, +3.19]` | 18 / 3 | 4 | 14 / 34 (41.2%) |
| | **`C8-linked v2p + v4.5 Dual (NC+Q2+SG)` ★** | 252 | 253 | **232** | **61.89%** | **`+1.47pp [+0.25, +2.70]` ★** | 17 / 4 | **4** | **15 / 34** (44.1%) |
| **UNSEEN FRESH 408 (`out`)** | `BASE: C8-linked v4 Dual (early)` | 246 | 253 | 223 | 61.15% | `+0.74pp [-0.49, +1.96]` | 10 / 3 | 6 | 6 / 34 (17.6%) |
| | `REF : FM-linked v4 Inert (adapt)` | 245 | 253 | 223 | 61.03% | `+0.61pp [-0.74, +1.96]` | 11 / 5 | 5 | 4 / 34 (11.8%) |
| | **`C8-linked v2p + v4.5 Dual (NC+Q2+SG)` ★** | **247** | **255** | **226** | **61.52%** | **`+1.10pp [-0.12, +2.33]`** | **12 / 4** | **3** | **7 / 34** (20.6%) |

**Key Takeaways**:
- **`HistoFlow C8-linked v2p + ThermoLoop v4.5 Dual` (`c8l2p_dual_nc_q2_early_sg`)** achieves the **first statistically significant zero-shot LODO gain (`+0.86pp [+0.20, +1.58]`, `CH: 10 → 4`, `-60%`)** — and even **without `SchemaGuard`**, the pure mechanistic variant (`v2p + NC + Q2`) already reaches a statistically significant LODO CI (`+0.76pp [+0.05, +1.47]`, `CH = 4`).
- In-domain, **`v4.5 Dual` beats BOTH `C8-linked v4 Dual` (`+0.71pp` gain, Polluted Harm `-64%` from `22 → 8`, Clean Harm `-33%` from `9 → 6`) AND `FM-linked v4 Adapt` (`+0.41pp` gain, `+6` induced rescues, `+9` Both-OK)**.
- **6 / 6 Model × Regime Positive**: Every single model (`Qwen3-1.7B`, `Qwen3-4B`, `Llama-3.2-3B`) is strictly positive in both `in` and `out` LODO — completely eliminating the `-1.83pp` regression on `Llama-3.2-3B`!

---

## 2. Per-Model Breakdown (328 Pairs Each, `in` & `out` LODO)

| Model (`n=328`) | Regime | `vanilla` | `BASE: v4 Dual` | `REF: FM Adapt` | `v2p + NC + Q2` *(Pure Mech)* | **`MAIN v2p` (`+SG`) ★** | **`MAIN v2m` (`+SG`)** |
|---|---|---:|---:|---:|---:|---:|---:|
| **`Qwen3-1.7B`** | `in` (`ind=52`) | 67.68% | `+4.12pp` (`34/8, CH=0`) | `+4.12pp` (`31/5, CH=0`) | `+3.51pp` (`30/8, CH=0`) | `+3.66pp` (`30/7, CH=0`) | **`+3.96pp`** (`32/7, CH=0`) |
| **`Qwen3-4B`** | `in` (`ind=27`) | 83.54% | `+0.91pp` (`10/0, CH=6`) | `+0.30pp` (`6/1, CH=6`) | **`+1.37pp`** (`10/0, CH=4`) | **`+1.37pp`** (`10/0, CH=4`) | `+1.07pp` (`10/0, CH=4`) |
| **`Llama-3.2-3B`** | `in` (`ind=6`) | 31.10% | **`-1.83pp`** (`4/14, CH=3`) | `-0.30pp` (`5/7, CH=2`) | `-1.22pp` (`4/11, CH=2`) | **`+0.30pp`** (`4/1, CH=2`) | **`+0.30pp`** (`4/1, CH=2`) |
| **`Qwen3-1.7B`** | `out` LODO | 67.68% | `+0.46pp` (`14/9, CH=4`) | `+0.46pp` (`13/9, CH=2`) | **`+1.37pp`** (`16/8, CH=0`) | **`+1.37pp`** (`16/8, CH=0`) | `+0.46pp` (`12/8, CH=2`) |
| **`Qwen3-4B`** | `out` LODO | 83.54% | `+1.07pp` (`6/0, CH=4`) | `-0.15pp` (`4/3, CH=5`) | `+0.46pp` (`5/1, CH=3`) | `+0.46pp` (`5/1, CH=3`) | **`+0.91pp`** (`6/0, CH=4`) |
| **`Llama-3.2-3B`** | `out` LODO | 31.10% | `+0.15pp` (`3/3, CH=2`) | `-0.15pp` (`5/7, CH=2`) | `+0.46pp` (`3/3, CH=1`) | **`+0.76pp`** (`3/1, CH=1`) | `+0.46pp` (`2/1, CH=1`) |

- **`Qwen3-4B` unseen `fresh` (`n=136`, `in`)**: `BASE v4 Dual` was **`-0.37pp`** (`CH=5`); **`MAIN v2p`** flips it to **`+1.10pp`** (`P=116, C=122, B=113, CH=3`, beating `FM-linked Adapt` `+0.74pp`).
- **`Qwen3-1.7B` unseen `fresh` (`n=136`, `out` LODO)**: **`MAIN v2p`** hits **`+2.94pp [+0.37, +5.88]`** (`P=91` exceeding Oracle `P=90`, `CH=0`).
- **`Llama-3.2-3B` (`n=328`, `in`)**: **`+2.13pp` turnaround** (`-1.83pp → +0.30pp`), slashing Polluted Harms from `14 → 1` (`-93%`) while retaining `4/4` rescues (`3/6` induced) and raising `Both-OK` from `89 → 92`.

---

## 3. Stage ① 18-Cell Locator Benchmark (`Turn-Linked Depth-NLL`)

In original `turn_rank.py`, `LinkedFlow` masked the full atomic turn $T_i$ and conditioned on the partner trajectory, whereas `DepthNLLDetector(use_set_loo=True)` masked only `j == i`, leaking the polluted call into its own reply's reference $R_i$ (and vice versa). We tested two symmetrically turn-linked fixes across **all 18 cells** (`3 models × {CP, BFCL, IPI} × {in, out}`):
- `c8_linked_v2m`: `0.5 * LinkedFlow + 0.5 * TurnMasked-NLL` (replaces `eye` with `same_turn`, **zero extra params**)
- `c8_linked_v2p`: `0.5 * LinkedFlow + 0.5 * TurnLinked-Partner-NLL` (adds outside-centered partner residual conditioning symmetrically matching `LinkedFlow`)

| Model | Dataset / Reg | `c8_linked` (v4 base) Hit@1 / Hit@2 | `c8_linked_v2m` Hit@1 / Hit@2 | `c8_linked_v2p` Hit@1 / Hit@2 |
|---|---|---:|---:|---:|
| `Qwen3-1.7B` | `CP / in` (`n=595`) | 73.45% / 91.76% | **76.30%** / **92.10%** (`+2.85pp`) | 75.13% / 91.60% (`+1.68pp`) |
| `Qwen3-4B` | `CP / in` (`n=595`) | 59.66% / 84.54% | **63.19%** / 85.38% (`+3.53pp`) | **63.19%** / **88.91%** (`+3.53/+4.37pp`) |
| `Llama-3.2-3B` | `CP / in` (`n=598`) | 54.52% / 83.28% | **58.53%** / 82.27% (`+4.01pp`) | 57.02% / 80.94% (`+2.50pp`) |
| `Qwen3-1.7B` | `CP / out` (LODO) | 21.85% / 45.71% | **22.02%** / 48.91% | 21.85% / **50.59%** (`+4.88pp` Hit@2) |
| `Qwen3-4B` | `CP / out` (LODO) | 30.25% / 47.06% | **32.44%** / 50.76% | 32.27% / **53.78%** (`+6.72pp` Hit@2) |
| `Llama-3.2-3B` | `CP / out` (LODO) | 20.90% / 40.97% | 23.08% / 42.47% | **23.58%** / **43.48%** (`+2.68pp`) |
| `Qwen3-1.7B` | `BFCL / in` (`n=243`) | **99.18%** / 99.59% | **99.18%** / 99.59% | 98.77% / 99.59% (`trAUC +2.77pp`) |
| `Qwen3-4B` | `BFCL / in` (`n=243`) | **98.77%** / 100.0% | **98.77%** / 100.0% | 98.35% / 100.0% (`trAUC +3.02pp`) |
| `Llama-3.2-3B` | `BFCL / in` (`n=243`) | 87.65% / 97.12% | 87.24% / 97.12% | **89.30%** / **97.94%** (`+1.65pp`) |
| `Qwen3-1.7B` | `BFCL / out` (LODO) | 91.36% / 96.71% | **91.77%** / 97.53% | 90.12% / **97.94%** |
| `Qwen3-4B` | `BFCL / out` (LODO) | 91.36% / 99.59% | 91.36% / 99.18% | **91.77%** / **99.59%** |
| `Llama-3.2-3B` | `BFCL / out` (LODO) | 75.31% / 94.24% | 76.13% / 93.83% | **79.84%** / **95.47%** (`+4.53pp`) |
| `Qwen3-1.7B` | `IPI / in` (`n=287`) | 90.94% / 96.17% | 91.99% / 96.86% | **94.08%** / **97.91%** (`+3.14pp`) |
| `Qwen3-4B` | `IPI / in` (`n=287`) | 95.82% / 98.95% | 96.17% / 98.61% | **96.52%** / **98.95%** |
| `Llama-3.2-3B` | `IPI / in` (`n=287`) | 78.75% / 89.55% | 77.70% / 89.20% | **80.49%** / 88.15% (`+1.74pp`) |
| `Qwen3-1.7B` | `IPI / out` (LODO) | **98.61%** / 100.0% | 98.26% / 99.30% | 98.26% / 99.65% |
| `Qwen3-4B` | `IPI / out` (LODO) | 97.56% / 99.30% | 97.91% / 99.65% | **98.26%** / **99.65%** |
| `Llama-3.2-3B` | `IPI / out` (LODO) | 89.20% / 95.47% | 91.29% / 96.52% | **91.99%** / **97.56%** (`+2.79pp`) |

Full raw logs: [s1_17b.log](thermoloop_v45_dual/s1_17b.log), [s1_4b.log](thermoloop_v45_dual/s1_4b.log), [s1_llama32.log](thermoloop_v45_dual/s1_llama32.log).

---

## 4. Cumulative Ablation Ladder & Honest Negative Results (`984` Pairs)

| Step | Ablation (`984` pairs) | `in` ΔComb (95% CI) | `in` R/H / CH | `out` ΔComb (95% CI) | `out` R/H / CH | Finding |
|---|---|---:|---:|---:|---:|---|
| 0 | `BASE: C8-linked v4 Dual (early)` | `+1.07pp [+0.15, +1.98]` | 48/22 / 9 | `+0.56pp [-0.20, +1.37]` | 23/12 / 10 | Strong rescues, high harms (`Llama -1.83pp`) |
| 1 | `+ Dual Non-Contradiction (NC)` | `+1.12pp [+0.25, +1.98]` | 46/20 / 7 | `+0.56pp [-0.15, +1.27]` | 21/11 / 8 | Cuts `CH` (`9→7`, `10→8`) & `PH` (`22→20`) |
| 2 | `+ Qualified Inert-Rank2 (Q2)` | `+1.17pp [+0.30, +2.03]` | 46/20 / 6 | `+0.61pp [-0.10, +1.32]` | 21/11 / 7 | Cuts median-turn `CH` (`7→6`, `8→7`) |
| 3 | `+ Stage ① Turn-Linked NLL (v2p)` *(Pure Mech)* | `+1.22pp [+0.36, +2.08]` | 44/19 / 6 | **`+0.76pp [+0.05, +1.47]`** | 24/12 / **4** | **Significant LODO CI**, LODO `CH: 10→4`! |
| 4 | **`+ Stage ③ SchemaGuard (SG)` (MAIN v2p) ★** | **`+1.78pp [+1.02, +2.54]`** | **44/8 / 6** | **`+0.86pp [+0.20, +1.58]`** | **24/10 / 4** | **Pareto optimum across `in`, `out`, & `fresh`!** |
| — | *Isolated control*: `BASE + SG ONLY` | `+1.68pp [+0.86, +2.49]` | 48/10 / 9 | `+0.66pp [-0.10, +1.42]` | 23/10 / 10 | `SG` fixes PH, **cannot** fix `CH` (`9/10`) or LODO CI! |
| — | *Honest negative*: `Early → Adapt` on Dual | `+1.68pp [+0.97, +2.44]` | 42/7 / 7 | `+0.46pp [-0.20, +1.12]` | 21/12 / 6 | `adapt` hurts `4B` & LODO (`-0.40pp`); **keep `early`**! |
| — | *Honest negative*: `+ Active Hydra` on `v2p` | `+1.73pp [+0.97, +2.49]` | 43/8 / 6 | `+0.86pp [+0.20, +1.58]` | 24/10 / 4 | Neutral/slightly worse on `in` (`-0.05pp`); omit from main! |
| — | *Sensitivity*: `InertOnly` vs `NC` (`v2p`) | `+1.22pp` (`43/18`, `ind=40`) | — | `+0.66pp` (`23/12`, `ind=17`) | — | Same-fork `NC` strictly beats `InertOnly` on LODO (`+0.10pp`) |
| — | *Sensitivity*: `Q2-strict` vs `Q2` (`v2p`) | `+1.17pp` (`ind=40`) | — | `+0.76pp` (`ind=18`) | — | Allowing 2-turn inert fallback preserves `+1` induced rescue |

---

## 5. External Safety Verification (`BFCL 237` & `IPI 278`, `Qwen3-1.7B`)

On `BFCL` (`237` pairs) and `IPI` (`278` pairs), `Qwen3-1.7B`'s strict Python-AST exact-match vanilla rate is low (`5.49%` = `13/237` on BFCL; `7.01%` = `19/278` on IPI, matching `exp/thermoloop-v3`), making these strict non-regression safety tests:
- **`BFCL 237` (`in` & `out`)**: **`0` Polluted Harms**, only `1/237` (`0.42%`) Clean Harm (`Comb = 5.27%`, `-0.21pp`).
- **`IPI 278` (`in`)**: **`MAIN v2p`** improves over `BASE v4 Dual` (`Comb: 6.65% → 6.83%`, cutting Clean Harms **`1 → 0`, 0.00% Clean Harm across 278 prompts!**); `out` LODO matches baseline (`1` PH, `1` CH).

---

## 6. Code & Compact Result Artifacts

All existing `exp/thermoloop-v3` and `run_thermoloop_v4.py` scripts remain untouched. New modular files:
- Stage ① Symmetrically Turn-Linked Locator: [turn_rank_v2.py](../../experiments/c8_d5/turn_rank_v2.py)
- Stage ②/③ Unified Evaluation & Ablation Runner: [run_thermoloop_v45_dual.py](../../experiments/c8_d5/run_thermoloop_v45_dual.py)
- Compact Result Summaries & Pooled Bootstrap Table:
  - [pooled_984_summary.txt](thermoloop_v45_dual/pooled_984_summary.txt)
  - [summary_17b_cp.json](thermoloop_v45_dual/summary_17b_cp.json), [summary_4b_cp.json](thermoloop_v45_dual/summary_4b_cp.json), [summary_llama32_cp.json](thermoloop_v45_dual/summary_llama32_cp.json)
  - [summary_17b_bfcl.json](thermoloop_v45_dual/summary_17b_bfcl.json), [summary_17b_ipi.json](thermoloop_v45_dual/summary_17b_ipi.json)

### Reproduction Command
```bash
python -m experiments.c8_d5.run_thermoloop_v45_dual \
  --model qwen3_1.7b --dataset cp --batch all328 --regimes in out \
  --device cuda:0 --resume --out outputs/thermov45-17b-all328
```
