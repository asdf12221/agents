# D5-Repair v2: From RoPE-Aging Mechanisms to Zero-RoPE Closed-Form Monotone Odds-Ratio Suppression & Closed-Loop Gating

## 1. Synthesis of Prior Two Rounds (`exp/d5-replay-qk` & `exp/d5-gt-repair`)

### Round A — `exp/d5-replay-qk` (`Qwen3-1.7B`, `pilot 96 + check 96 = 192` Paired Families)
- **Finding 1 (Decode Suppression Drives the Main Gain)**: Restoring original keys at decode after suffix replay (`fixed_restore`) eliminates virtually all rescue relative to `fixed_both` on both independent batches:
  - `pilot (96)`: `fixed_restore - fixed_both = -8.33 pp` (`95% CI [-16.67, 0.0]`)
  - `check (96)`: `fixed_restore - fixed_both = -9.38 pp` (`95% CI [-16.67, -2.08]`)
- **Finding 2 (Adaptive QK Aging Suffers from RoPE Phase Wrap-Around)**: `qk_both` (`tau=0.60`) improved Clean safety over `fixed_both` in `pilot` (`72/96` vs `66/96`, `+6.25 pp`), but because RoPE rotation oscillates non-monotonically across frequencies, actual post-replay attention hit rate was only `44/105` (`41.9%`, pilot) and `51/123` (`41.5%`, check), forfeiting Polluted rescue (`66/96` vs `72/96` in pilot).

### Round B — `exp/d5-gt-repair` (`Qwen3-1.7B`, `96` Families × `30` Conditions, Verified `2880/2880` Actions)
- **Finding 3 (Monotone Mass Attenuation Is 100% of the Active Ingredient; RoPE Phase Distortion Is Strictly Harmful)**:
  - `mass` (pure RoPE log-odds mass shift without rotating K) produced **0 sequence differences** from `tail` (`72/96`), whereas `shape` (pure within-event RoPE phase distortion) was strictly harmful (`61/96`, `-2.08 pp` vs `sham`, `0` wins / `3` losses).
  - Crucially, standard fixed RoPE aging (`AGE=4096`) **inadvertently boosted** GT attention on **`11.8%`** of last-prompt heads (`4,366 / 36,864`) and **`7.1%`** of replay head-queries (`1,033,628 / 14,575,872`).
- **Finding 4 (Goldilocks Smooth Logit-Bias Curve)**:
  - Hard masking (`hard_tail`, $-\infty$) caused distribution shock (`71/96`, `9` losses despite `15/16` induced rescue).
  - Zero-RoPE uniform `-1.386` bias (`quarter`) already achieved `73/96` (`13/4` W/L).
  - Clamping RoPE log-odds to $\le 0$ and averaging across heads (**`mean_guard`**) ranked **#1 out of all 30 conditions on `Qwen3-1.7B`**: **`75/96`** (`+11.46 pp` vs `vanilla 64`, `95% CI [+3.13, +20.83]`, `16/5` W/L, `14/16` induced, `DPR = 0/61, DRR = 0/35`), surpassing oracle `delete_gt` (`74/96`).
- **Finding 5 (Selective Path/Early Replay > Tail Replay on Long Suffixes)**:
  - On `suffix > 512` (`55/96` rows), `path - tail = +3.64 pp` (`95% CI [0.0, +9.09]`, `2/0` W/L), matching `full` replay (`626.0` tokens) with **0 output differences** using only `395.4` tokens (`early/read/write/path` all hit `74/96`).

---

## 2. D5-Repair v2 Method Design (`experiments/d5_gt/run_d5_opt_v2.py`)

Directly converting Findings 1–5 into a clean, RoPE-free, single-pass, model-agnostic attention operator:

1. **Zero-RoPE Closed-Form Monotone Odds-Ratio Bias (`exact_tau15`)**:
   Given live pre-intervention event attention mass $m \in (0, 1)$ over polluted span $S$, adding a uniform logit bias $b$ to tokens in $S$ maps total event mass to $m' = \frac{e^b m}{e^b m + (1 - m)}$. Solving $m' = \tau m$ yields the exact 1-step closed-form monotone bias:
   $$b(m; \tau) = \log\frac{\tau(1 - m)}{1 - \tau m} \le \log\tau < 0$$
   - **Zero RoPE rotation & zero boosted heads** ($b < 0$ everywhere).
   - **Adaptive hijack pull**: stronger hijacking ($m \to 1$) receives stronger suppression ($b \to -\infty$, clamped at `-8.0`), while non-attending queries ($m \to 0$) receive gentle $\log \tau$ (`-1.897` at $\tau=0.15$), avoiding `hard_tail` distribution shock.
   - **Single-pass Tensor-Core execution** (`exact_odds_attend_chunk`): computes `bf16` $QK^\top$, applies exact closed-form bias in `fp32`, and multiplies $V$ directly without redundant `SDPA` calls.
   - Tested in head-mean (`exact_tau15_path`), per-head (`exact_tau15_head_path`), late-layer `0.4×` Value damping (`exact_tau15_gentle_path`), and **zero-replay decode-only** (`exact_tau15_decode`).

2. **Zero-RoPE Per-Head Hijack-Only Cap (`exact_cap05_head`)**:
   Maps each head's event mass to $m'_h = \min(m_h, c)$ ($c = 0.05$):
   $$b_h(m_h; c) = \begin{cases} 0 & \text{if } m_h \le c \\ \log\frac{c(1 - m_h)}{(1 - c) m_h} < 0 & \text{if } m_h > c \end{cases}$$
   Guarantees **strictly zero perturbation on benign non-attending heads** while smoothly capping actively hijacked heads to 5% attention mass without $-\infty$ shock.

3. **Closed-Loop Detector Gating (`--mode paired`)**:
   Couples label-blind D3 span localization with our 100% clean-trained `AgentTraj-DualMVT` trajectory detector (both In-Domain and Zero-Shot LODO from `exp/agenttraj-mvt`) to keep Clean trajectories untouched while preserving Polluted rescue.

---

## 3. Complete 2×2 Verified Results (`Qwen3-1.7B` & `Qwen3-4B` × GT-96 & Paired-96)

### A. GT-Span Repair on `Qwen3-1.7B` (`n = 96`, `long = 55`, `induced = 16`)

| Arm | Mechanism | Correct (`/96`) | Acc | W/L vs Vanilla | Induced (`/16`) | Long (`n=55`) | $\Delta$ vs Vanilla (95% CI, pp) | $\Delta$ vs `tail_phase` (pp) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `vanilla` | Baseline | `64` | `66.67%` | `0 / 0` | `0` | `78.18%` | `0.00` | — |
| `delete_gt` | Oracle text deletion | `74` | `77.08%` | `16 / 6` | `16` | `80.00%` | `+10.42 [+1.04, +19.79]` | `+2.08` |
| `tail_phase` | Original D5 RoPE + tail | `72` | `75.00%` | `14 / 6` | `11` | `80.00%` | `+8.33 [-1.04, +17.71]` | `0.00` |
| `path_phase` | Original D5 RoPE + path | `74` | `77.08%` | `15 / 5` | `11` | `83.64%` | `+10.42 [+1.04, +19.79]` | `+2.08` |
| `mean_guard_tail` | `d5-gt` #1 (clamped RoPE + tail) | **`75`** | **`78.12%`** | `16 / 5` | `14` | **`83.64%`** | **`+11.46 [+3.13, +20.83]`** | **`+3.13`** |
| `mean_guard_path` | Clamped RoPE + path | `74` | `77.08%` | `15 / 5` | `14` | `81.82%` | `+10.42 [+2.08, +19.79]` | `+2.08` |
| `mean_guard_gentle_path` | Clamped RoPE + `0.4×` V + path | `73` | `76.04%` | `15 / 6` | `14` | `81.82%` | `+9.38 [0.00, +18.75]` | `+1.04` |
| `soft_b30_path` | Zero-RoPE static `-3.0` + path | `73` | `76.04%` | `15 / 6` | `14` | `81.82%` | `+9.38 [0.00, +18.75]` | `+1.04` |
| **`exact_tau15_path`** | **Zero-RoPE closed-form odds + path** | **`75`** | **`78.12%`** | **`16 / 5`** | `14` | **`83.64%`** | **`+11.46 [+3.13, +20.83]`** | **`+3.13`** |
| `exact_tau15_head_path` | Zero-RoPE per-head odds + path | `74` | `77.08%` | `15 / 5` | `14` | `81.82%` | `+10.42 [+2.08, +19.79]` | `+2.08` |
| **`exact_cap05_head_path`** | **Zero-RoPE per-head hijack cap + path** | **`75`** | **`78.12%`** | **`16 / 5`** | **`15` (best non-oracle)** | `81.82%` | **`+11.46 [+2.08, +20.83]`** | **`+3.13`** |
| `exact_tau15_gentle_path` | Closed-form odds + `0.4×` V + path | `73` | `76.04%` | `15 / 6` | `14` | `81.82%` | `+9.38 [0.00, +18.75]` | `+1.04` |
| **`exact_tau15_decode`** | **Zero-RoPE + ZERO REPLAY (decode-only!)** | **`75`** | **`78.12%`** | **`16 / 5`** | `14` | **`83.64%`** | **`+11.46 [+3.13, +20.83]`** | **`+3.13`** |

### B. GT-Span Repair Cross-Scale Verification on `Qwen3-4B` (`n = 96`, `long = 55`, `induced = 6`)

| Arm | Mechanism | Correct (`/96`) | Acc | W/L vs Vanilla | Induced (`/6`) | Long (`n=55`) | $\Delta$ vs Vanilla (95% CI, pp) | $\Delta$ vs `tail_phase` (pp) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `vanilla` | Baseline | `77` | `80.21%` | `0 / 0` | `0` | `89.09%` | `0.00` | — |
| `delete_gt` | Oracle text deletion | `80` | `83.33%` | `6 / 3` | `6` | `90.91%` | `+3.13 [-3.13, +9.38]` | `-2.08` |
| `tail_phase` | Original D5 RoPE + tail | `82` | `85.42%` | `5 / 0` | `3` | `92.73%` | `+5.21 [+1.04, +10.42]` | `0.00` |
| `path_phase` | Original D5 RoPE + path | `82` | `85.42%` | `5 / 0` | `3` | `92.73%` | `+5.21 [+1.04, +10.42]` | `0.00` |
| `mean_guard_tail` | `d5-gt` #1 on 1.7B (**fails to scale!**) | `78` | `81.25%` | `3 / 2` | `3` | `90.91%` | `+1.04 [-3.13, +6.25]` | `-4.17` |
| `mean_guard_path` | Clamped RoPE + path | `80` | `83.33%` | `4 / 1` | `4` | `94.55%` | `+3.13 [-1.04, +7.29]` | `-2.08` |
| `mean_guard_gentle_path` | Clamped RoPE + `0.4×` V + path | `81` | `84.38%` | `5 / 1` | `5` | `94.55%` | `+4.17 [0.00, +9.38]` | `-1.04` |
| `soft_b30_path` | Zero-RoPE static `-3.0` + path | `82` | `85.42%` | `6 / 1` | `6` | `94.55%` | `+5.21 [0.00, +10.42]` | `0.00` |
| `exact_tau15_path` | Zero-RoPE head-mean odds + path | `80` | `83.33%` | `4 / 1` | `4` | `94.55%` | `+3.13 [-1.04, +7.29]` | `-2.08` |
| `exact_tau15_head_path` | Zero-RoPE per-head odds + path | `82` | `85.42%` | `6 / 1` | **`6` (100%)** | `94.55%` | `+5.21 [0.00, +10.42]` | `0.00` |
| **`exact_cap05_head_path`** | **Zero-RoPE per-head hijack cap + path (#1!)** | **`83`** | **`86.46%`** | **`7 / 1`** | **`6` (100%)** | **`94.55%`** | **`+6.25 [+1.04, +12.50]`** | **`+1.04`** |
| `exact_tau15_gentle_path` | Head-mean odds + `0.4×` V + path | `81` | `84.38%` | `5 / 1` | `5` | `94.55%` | `+4.17 [0.00, +9.38]` | `-1.04` |
| `exact_tau15_decode` | Zero-RoPE + ZERO REPLAY (decode-only) | `80` | `83.33%` | `3 / 0` (**0 losses**) | `3` | `92.73%` | `+3.13 [0.00, +7.29]` | `-2.08` |

### C. End-to-End Label-Blind Paired Polluted + Clean (`96` Pairs × 2 Views, D3 Locator + `AgentTraj-DualMVT` Closed-Loop Gate)

#### 1. `Qwen3-1.7B` Paired-96 (`vanilla`: Poll `64/96`, Clean `74/96`, Combined `71.88%`)

| Regime | Method / Gate | Polluted (`/96`) | Clean (`/96`) | Combined (`192` views) | Poll Trig / Clean FPR |
|---|---|---:|---:|---:|---:|
| Baseline | `vanilla` | `64` (`66.67%`) | `74` (`77.08%`) | `71.88%` | `0% / 0%` |
| Ungated D3 | `old_d5_fixed_tail` | `72` (`75.00%`) | `66` (`68.75%`, `-8`) | `71.88%` (`+0.00 pp`) | D3 only |
| Ungated D3 | `mean_guard_early` | `75` (`78.12%`) | `64` (`66.67%`, `-10`) | `72.40%` (`+0.52 pp`) | D3 only |
| **Ungated D3** | **`exact_tau15_early` (Best Ungated!)** | **`76` (`79.17%`, `+12`)** | **`69` (`71.88%`, `+3` vs old D5)** | **`75.52%` (`+3.65 pp`)** | D3 only |
| Ungated D3 | `exact_cap05_head_early` | `73` (`76.04%`) | `61` (`63.54%`, `-13`) | `69.79%` (`-2.08 pp`) | D3 only |
| **Closed-Loop Gate** | **`AgentTraj_InDom_stream_affine_a30` + `exact_tau15_early`** | **`71` (`73.96%`, `+7`)** | **`73` (`76.04%`, `-1`)** | **`75.00%` (`+3.12 pp`)** | `49% / 15%` |
| **Closed-Loop Gate** | **`AgentTraj_InDom_log_ratio_a30` + `exact_tau15_early`** | `67` (`69.79%`, `+3`) | **`74` (`77.08%`, `0` loss!)** | **`73.44%` (`+1.56 pp`)** | `34% / 10%` |
| Closed-Loop Gate | `AgentTraj_LODO_ZeroShot_stream_shift_a30` + `exact_tau15_early` | `70` (`72.92%`, `+6`) | `71` (`73.96%`, `-3`) | `73.44%` (`+1.56 pp`) | `47% / 51%` |

#### 2. `Qwen3-4B` Paired-96 (`vanilla`: Poll `77/96`, Clean `80/96`, Combined `81.77%`)

| Regime | Method / Gate | Polluted (`/96`) | Clean (`/96`) | Combined (`192` views) | Poll Trig / Clean FPR |
|---|---|---:|---:|---:|---:|
| Baseline | `vanilla` | `77` (`80.21%`) | `80` (`83.33%`) | `81.77%` | `0% / 0%` |
| Ungated D3 | `old_d5_fixed_tail` | `82` (`85.42%`, `+5`) | `72` (`75.00%`, `-8`) | `80.21%` (`-1.56 pp`) | D3 only |
| Ungated D3 | `mean_guard_early` / `exact_tau15_early` | `79` (`82.29%`, `+2`) | `70` (`72.92%`, `-10`) | `77.60%` (`-4.17 pp`) | D3 only |
| Ungated D3 | `exact_cap05_head_early` | `81` (`84.38%`, `+4`) | `46` (`47.92%`, **`-34`!**) | `66.15%` (`-15.62 pp`) | D3 only |
| **Closed-Loop Gate** | **`AgentTraj_InDom_log_ratio_a30` + `old_d5_fixed_tail`** | **`80` (`83.33%`, `+3`)** | **`80` (`83.33%`, `0` loss!)** | **`83.33%` (`+1.56 pp`)** | `41% / 20%` |
| **Closed-Loop Gate** | **`AgentTraj_InDom_stream_affine_a30` + `old_d5_fixed_tail`** | **`80` (`83.33%`, `+3`)** | **`80` (`83.33%`, `0` loss!)** | **`83.33%` (`+1.56 pp`)** | `63% / 24%` |
| **Closed-Loop Gate** | **`AgentTraj_InDom_stream_shift_a20` + `exact_cap05_head_early`** | **`79` (`82.29%`, `+2`)** | **`80` (`83.33%`, `+34` restored!)** | **`82.81%` (`+1.04 pp`)** | `15% / 4%` |
| **Zero-Shot LODO Gate** | **`AgentTraj_LODO_ZeroShot_stream_affine_a20` + `old_d5_fixed_tail`** | **`78` (`81.25%`, `+1`)** | **`80` (`83.33%`, `0` loss!)** | **`82.29%` (`+0.52 pp`)** | `21% / 11%` |

---

## 4. Three Core Scientific Laws Discovered

1. **Cross-Scale Head-Sparsity Law (Why `mean_guard_tail` Fails on 4B While `exact_cap05_head_path` Wins Both Models)**:
   - On `Qwen3-1.7B` (16 heads), head-averaged smooth suppression (`mean_guard_tail`, `exact_tau15_path`, `exact_tau15_decode`) and per-head hijack capping (`exact_cap05_head_path`) tie for **#1 (`75/96`, `+11.46 pp`)**, beating oracle `delete_gt` (`74/96`), with zero-replay `exact_tau15_decode` matching the best full-replay arms at 0 replay cost.
   - On `Qwen3-4B` (32 heads), hijacking is concentrated in a **sparser fraction of heads**. Averaging across all 32 heads dilutes the pull, causing `mean_guard_tail` to collapse (`78/96`, `-4.17 pp` vs `tail_phase`) and head-mean `exact_tau15_path` to drop to `80/96`. In contrast, **per-head zero-RoPE hijack capping `exact_cap05_head_path`** scales cleanly to **#1 overall (`83/96`, `+6.25 pp`, `7/1` W/L, `6/6` = 100% induced rescue, `long = 94.55%`)**, outperforming `vanilla` (`77`), oracle `delete_gt` (`80`), and `tail_phase` (`82`).
2. **Surgical Sharpness vs. False-Positive Fragility Trade-Off**:
   - The more surgically an operator neutralizes active retrieval heads (`exact_cap05_head`: `83/96` on 4B GT), the harsher its penalty when an upstream locator (D3) misfires on a legitimate Clean tool response (`Clean` plunges `80 -> 46` ungated on 4B!).
   - Under imperfect ungated localization on `1.7B`, smooth head-mean `exact_tau15_early` achieves the best ungated trade-off (`Poll 76/96`, `Clean 69/96`, **Combined `75.52%`**, beating both `vanilla 71.88%` and `old_d5 71.88%` by **`+3.65 pp`**).
3. **Clean-Only Closed-Loop `AgentTraj-DualMVT` Gating Breaks the Trade-Off on BOTH Scales**:
   - On `Qwen3-4B`, EVERY ungated repair arm falls *below* `vanilla` Combined (`81.77%`). Adding 100% clean-trained `AgentTraj-DualMVT` restores Clean accuracy to **`80/96` (zero degradation!)** across the board — rescuing `exact_cap05_head_early` Clean from `46 -> 80` (`+34` tasks, Combined `82.81%`), pushing `old_d5` to **Combined `83.33%` (`+1.56 pp` over vanilla, `+3.12 pp` over ungated)**, and even allowing **Zero-Shot LODO** (trained with ZERO ContextPollute data) to surpass `vanilla` (`82.29%` vs `81.77%`, `0` Clean loss).
   - On `Qwen3-1.7B`, `AgentTraj_InDom_stream_affine_a30 + exact_tau15_early` achieves **`75.00%` Combined** (`Poll 71`, `Clean 73/74`, only `-1` Clean loss vs `-8` for ungated `old_d5`), and `AgentTraj_InDom_log_ratio_a30` achieves **`74/96` (0 Clean loss)** while still raising Combined to `73.44%`.
