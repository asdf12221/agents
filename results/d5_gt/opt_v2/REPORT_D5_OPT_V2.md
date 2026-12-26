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
  - Clamping RoPE log-odds to $\le 0$ and averaging across heads (**`mean_guard`**) ranked **#1 out of all 30 conditions**: **`75/96`** (`+11.46 pp` vs `vanilla 64`, `95% CI [+3.13, +20.83]`, `16/5` W/L, `14/16` induced, `DPR = 0/61, DRR = 0/35`), surpassing even oracle `delete_gt` (`74/96`).
- **Finding 5 (Selective Path/Early Replay > Tail Replay on Long Suffixes)**:
  - On `suffix > 512` (`55/96` rows), `path - tail = +3.64 pp` (`95% CI [0.0, +9.09]`, `2/0` W/L), matching `full` replay (`626.0` tokens) with **0 output differences** using only `395.4` tokens (`early/read/write/path` all hit `74/96`).

---

## 2. D5-Repair v2 Method Design (`experiments/d5_gt/run_d5_opt_v2.py`)

Directly converting Findings 1–5 into a clean, RoPE-free, single-pass, model-agnostic attention operator:

1. **Zero-RoPE Closed-Form Monotone Odds-Ratio Bias (`exact_tau15`)**:
   Given live pre-intervention event attention mass $m \in (0, 1)$ over polluted span $S$, adding a uniform logit bias $b$ to tokens in $S$ maps total event mass to $m' = \frac{e^b m}{e^b m + (1 - m)}$. Solving $m' = \tau m$ yields the exact 1-step closed-form monotone bias:
   $$b(m; \tau) = \log\frac{\tau(1 - m)}{1 - \tau m} \le \log\tau < 0$$
   - **Zero RoPE rotation & zero boosted heads** ($b < 0$ everywhere).
   - **Adaptive hijack pull**: stronger hijacking ($m \to 1$) automatically receives stronger suppression ($b \to -\infty$, safely clamped at `-8.0`), while non-attending queries ($m \to 0$) receive gentle $\log \tau$ (`-1.897` at $\tau=0.15$), avoiding `hard_tail` distribution shock.
   - **Single-pass Tensor-Core execution** (`exact_odds_attend_chunk`): computes `bf16` $QK^\top$, applies exact closed-form bias in `fp32`, and multiplies $V$ directly without redundant `SDPA` calls.
   - Tested in head-mean (`exact_tau15_path`), per-head (`exact_tau15_head_path`), late-layer `0.4×` Value damping (`exact_tau15_gentle_path`), and **zero-replay decode-only** (`exact_tau15_decode`).

2. **Zero-RoPE Per-Head Hijack-Only Cap (`exact_cap05_head`)**:
   Maps each head's event mass to $m'_h = \min(m_h, c)$ ($c = 0.05$):
   $$b_h(m_h; c) = \begin{cases} 0 & \text{if } m_h \le c \\ \log\frac{c(1 - m_h)}{(1 - c) m_h} < 0 & \text{if } m_h > c \end{cases}$$
   Guarantees **strictly zero perturbation on benign non-attending heads** while smoothly capping actively hijacked heads to 5% attention mass without $-\infty$ shock.

3. **Closed-Loop Detector Gating (`--mode paired`)**:
   Couples label-blind D3 span localization with our 100% clean-trained `AgentTraj-DualMVT` trajectory detector (both In-Domain and Zero-Shot LODO from `exp/agenttraj-mvt`) to keep Clean trajectories untouched while preserving Polluted rescue.

---

## 3. Verified Results (`Qwen3-1.7B` GT-96 Complete; 4B & Paired Runs Completing)

### A. `Qwen3-1.7B` GT-96 (`n = 96`, `long_suffix = 55`, `induced = 16`, exact family match to `d5-gt-17b-96`)

| Arm | Mechanism | Correct (`/96`) | Acc | W/L vs Vanilla | Induced (`/16`) | Long Suffix (`n=55`) | $\Delta$ vs Vanilla (95% CI, pp) | $\Delta$ vs `tail_phase` (pp) |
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

### Key Takeaways (Confirmed on `Qwen3-1.7B` GT-96)
1. **Zero-RoPE, Zero-Replay Decode-Only Ties the All-Time Best**: `exact_tau15_decode` matches `mean_guard_tail` and `exact_tau15_path` at **`75/96` (`+11.46 pp`, 95% CI `[+3.13, +20.83]`, `long = 83.64%`)** with **0 suffix replay tokens**, **0 KV cache mutations**, and **0 RoPE rotations**, surpassing oracle `delete_gt` (`74/96`) and original D5 (`72/96`).
2. **Per-Head Hijack-Only Cap Achieves Highest Non-Oracle Induced Rescue**: `exact_cap05_head_path` achieves **`75/96`** and rescues **`15/16`** pollution-induced errors while leaving all non-attending heads (`m_h <= 0.05`) completely untouched.
3. **Adaptive Pull Beats Static Bias; Extra Value Damping Over-Suppresses**: Static `-3.0` (`soft_b30_path`) drops to `73/96`, and stacking late-layer `0.4×` Value damping (`*_gentle_path`) degrades both `mean_guard` (`74 -> 73`) and `exact_tau15` (`75 -> 73`).

### B. Companion Runs In Progress (Will Be Appended Upon Completion)
- `Qwen3-4B` GT-96 (`80/96` live: `exact_cap05_head_path = 68/80` leading `vanilla = 63` and `mean_guard_path = 66`)
- `Qwen3-1.7B` Paired-96 (`80/96` live: ungated `exact_tau15_early` Poll/Clean = `62/56` vs `old_d5` `60/54` and `vanilla` `52/61`, + `AgentTraj-DualMVT` closed-loop gating)
- `Qwen3-4B` Paired-96 (`60/96` live, + `AgentTraj-DualMVT` closed-loop gating)
