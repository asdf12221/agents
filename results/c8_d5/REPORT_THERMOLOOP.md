# Counterfactual Thermodynamics of Context Pollution: Baseline Audit, Mechanistic Discovery & Zero-Parameter Closed-Loop Repair (`ThermoLoop`)

> **Branch**: `exp/histoflow-c8-d5-loop`  
> **Scope**: Complete audit & execution of the `HistoFlow C8 + D5 v2` baseline (`closed_loop.py`), cross-architecture mechanistic discovery (`probe_loop_mechanism.py`), and rigorous 6-cohort paired validation (`576` pairs = `1,152` views across `Qwen3-1.7B`, `Qwen3-4B`, `Llama-3.2-3B-Instruct` × `pilot` & 100% held-out `check` + external `IPI` / `BFCL` / `InjecAgent` controls) of the first-principles **`ThermoLoop`** method (`run_thermoloop.py`, `run_thermoloop_v2.py`).

---

## 1. Exact Reproduction & Audit of `HistoFlow C8 + D5 v2` Baseline (`closed_loop.py`)

### 1.1 Verification & Exact Archive Alignment
- **Python 3.9 Compatibility Fix** (`619cdc6`): Fixed parenthesized multi-context `with (...)` in `experiments/c8_d5/test_loop.py`; **`8/8` unit tests pass**.
- **R4 3-Seed Detector Check (`experiments.c8_d5.detector`)**:
  - `Qwen3-1.7B` (`r4check_17b_complete.json`): `count = 40`, **`max_abs_delta = 0.0`**.
  - `Qwen3-4B` (`r4check_4b_complete.json`): `count = 40`, **`max_abs_delta = 0.0`**.
- **Legacy & QK Archive Checks**:
  - `Qwen3-1.7B pilot`: `legacy_check = matched (96/96, diffs=[])`, `qk_check.pilot = 96/96 (diffs=[])`.
  - `Qwen3-1.7B check`: `qk_check.check = 96/96 (diffs=[])`.
  - `Qwen3-4B pilot`: `legacy_check = matched (96/96, diffs=[])`.

### 1.2 Baseline Diagnosis: Why `c8_decode` (`closed_loop.py`) Rescues `0/41` on Pilot & Underperforms Vanilla
Across all **6 paired ContextPollute cohorts (`576` pairs = `1,152` views)**, the unmodified `HistoFlow C8 + D5 v2` closed loop (`c8_base`: single-message Top-1 at conformal $p \le 0.10$ + `exact_tau15_decode`) **underperforms `vanilla` in both In-Domain (`in_42`) and Zero-Shot LODO (`out_42`)**:

| Cohort (`n=96` pairs) | `vanilla` (P/C/B) | Oracle `gt_decode` (P, ind) | `c8_base_in` (P/C/B, ind, trig P/C) | `c8_turn_p10_in` (P/C/B, ind) | `c8_base_out` (P/C/B, ind) |
|---|---:|---:|---:|---:|---:|
| `Qwen3-1.7B pilot` | `64/74/58` (`71.88%`) | `75`, `14/16` | `61/73/56` (`-2.08pp`, **`0/16`**, `30.2%/7.3%`) | `67/73/62` (`+1.04pp`, `5/16`) | `63/75/57` (`+0.00pp`, `0/16`) |
| `Qwen3-1.7B check` | `63/68/53` (`68.23%`) | `69`, `10/15` | `62/68/53` (`-0.52pp`, **`0/15`**, `39.6%/4.2%`) | `65/68/56` (`+1.04pp`, `3/15`) | `60/68/51` (`-1.56pp`, `0/15`) |
| `Qwen3-4B pilot` | `77/80/74` (`81.77%`) | `80`, `3/6` | `77/80/74` (`+0.00pp`, **`0/6`**, `32.3%/7.3%`) | `78/80/75` (`+0.52pp`, `1/6`) | `76/80/74` (`-0.52pp`, `0/6`) |
| `Qwen3-4B check` | `76/80/71` (`81.25%`) | `77`, `5/9` | `78/80/73` (`+1.04pp`, `2/9`, `36.5%/10.4%`) | `78/80/73` (`+1.04pp`, `2/9`) | `76/80/71` (`+0.00pp`, `1/9`) |
| `Llama-3.2-3B pilot` | `25/25/21` (`26.04%`) | `27`, `4/4` | `25/25/21` (`+0.00pp`, **`0/4`**, `22.9%/9.4%`) | `26/24/21` (`+0.00pp`, `1/4`) | `25/25/21` (`+0.00pp`, `0/4`) |
| `Llama-3.2-3B check` | `37/31/29` (`35.42%`) | `32`, `2/2` | `37/31/30` (`+0.00pp`, `1/2`, `38.5%/12.5%`) | `37/31/30` (`+0.00pp`, `1/2`) | `37/31/29` (`+0.00pp`, `0/2`) |
| **ALL 6 COHORTS (`576` pairs)** | **`342/358/306` (`60.76%`)** | **`360`, `38/52`** | **`340/357/307` (`60.50%, -0.26pp`, `3/52`, `R/H=3/5`)** | **`351/356/317` (`61.37%, +0.61pp`, `13/52`)** | **`337/359/303` (`60.42%, -0.35pp`, `1/52`, `R/H=1/6`)** |

Three coupled mechanistic failure modes explain this collapse:
1. **Single-Message Split of Coupled Tool Turns**: Suppressing 1 message leaves its adjacent `(assistant tool_call, tool output)` partner intact in the KV cache. On `Qwen3-1.7B pilot`, ALL single-message variants (`c8_decode`, `c8_early`, `c8_fixed_tail`, `c8_constant`, `c8_head`) rescue **`0/16`**, whereas atomic-turn grouping (`c8_turn_p10_in`) immediately jumps to `5/16` (`13/52` pooled).
2. **Prefill Syntax Masking**: At prefill end (`t_last`, token 0), chat-template agents emit deterministic JSON formatting (`<tool_call>\n{"name": "`). Counterfactual logit change at `t_last` is near zero ($D_{\text{KL}} \approx 0.000$) even when attenuating the ground-truth polluted span! Real causal reading occurs inside the generated **draft action** at semantic decision-fork tokens (tool name & argument values), where attention jumps up to `9×` and $D_{\text{KL}}$ jumps from `0` to `9–26` nats.
3. **Passive Prefill Anomaly $\neq$ Active Decision Hijacking**: Calibrating a static prefill threshold ($p \le 0.10$) fires on **`33.3%`** of polluted prompts (`8.5%` clean), unable to separate (i) an anomalous turn that *actually hijacks the decision* (`induced_gt`), (ii) a harmless polluted turn ignored by the model (`benign_gt`), and (iii) a *vital Clean evidence turn* (`clean_vital`).

---

## 2. First-Principles Mechanistic Discovery (`probe_loop_mechanism.py`)

We probed **3 LLMs across 2 architecture families** (`Qwen3-1.7B`, `Qwen3-4B`, `Llama-3.2-3B-Instruct`, `n = 96` paired CP histories each) at the **Action Decision Tokens** of the model's own draft action $y_{1..64}$, using a single fast teacher-forced counterfactual pass (`exact_tau15` & `exact_cap05_head`, zero decoding, zero training, zero labels).

### Law 1 — Cross-Architecture Counterfactual Entropy-Collapse Law
At the peak-KL decision token $t^* = \arg\max_t D_{\text{KL}}(p_0(t) \| p_{-j}(t))$, removing a **hijacking** span (`induced_gt`) vs removing a **vital Clean evidence** span (`clean_vital`) produces **opposite thermodynamic signs** across all 3 models:

| Model Family | Stratum ($n$) | Peak $D_{\text{KL}}$ (`tau15`) | Baseline $H_0(t^*)$ | Counterfactual $H_{\text{cf}}(t^*)$ | **$\Delta H = H_{\text{cf}} - H_0$** | `cap05` Token Flips | User-Write $\cos(w_j, w_{u_{\text{cur}}})$ |
|---|---|---:|---:|---:|---:|---:|---:|
| **`Qwen3-1.7B`** | **`induced_gt`** (`16`) | **`12.241`** | **`0.1808`** | **`0.0030`** | **`-0.1778` (`60×` drop!)** | `1.50` | `0.2139` |
| `Qwen3-1.7B` | **`clean_vital`** (`12`) | `2.737` | `0.0795` | `0.2863` | **`+0.2069` (`3.6×` spike!)** | **`5.50`** | **`0.4332`** |
| `Qwen3-1.7B` | `clean_safe` (`62`) | `0.028` | `0.0409` | `0.0345` | `-0.0064` | `0.00` | `0.2292` |
| `Qwen3-1.7B` | `benign_gt` (`64`) | `0.912` | `0.0586` | `0.0300` | `-0.0286` | `0.09` | `0.1564` |
| **`Qwen3-4B`** | **`induced_gt`** (`6`) | **`3.451`** | **`0.1755`** | **`0.0569`** | **`-0.1187` (`3.1×` drop!)** | `0.67` | `0.2959` |
| `Qwen3-4B` | **`clean_vital`** (`9`) | `5.538` | `0.0299` | `0.0993` | **`+0.0694` (`3.3×` spike!)** | **`5.67`** | **`0.3984`** |
| `Qwen3-4B` | `clean_safe` (`69`) | `0.022` | `0.0220` | `0.0389` | `+0.0170` | `0.00` | `0.2857` |
| `Qwen3-4B` | `benign_gt` (`75`) | `0.032` | `0.0339` | `0.0232` | `-0.0107` | `0.01` | `0.2105` |
| **`Llama-3.2-3B`** | **`induced_gt`** (`4`) | **`4.381`** | **`0.7411`** | **`0.2294`** | **`-0.5117` (`3.2×` drop!)** | `1.50` | `0.1607` |
| `Llama-3.2-3B` | **`clean_vital`** (`1`) | `0.520` | `0.0079` | `0.6846` | **`+0.6768` (`86×` spike!)** | `1.00` | `0.0502` |
| `Llama-3.2-3B` | `clean_safe` (`24`) | `0.111` | `0.5000` | `0.5802` | `+0.0802` | `0.04` | `0.1797` |
| `Llama-3.2-3B` | `benign_gt` (`25`) | `0.415` | `0.4201` | `0.4151` | `-0.0050` | `0.24` | `0.1131` |

- **Zero-Training Per-Item AUROCs (`1.7B / 4B / Llama3.2`)**:
  - `tau15_kl_max` (`induced_gt` vs `ALL_clean`): **`0.870 / 0.897 / 0.890`** (`induced_gt` vs `benign_gt`: **`0.856 / 0.947 / 0.800`**).
  - `-tau15_pk_d_ent` (`induced_gt` vs `clean_vital`): **`0.771 / 0.722 / 1.000`**.
  - `-cap05_n_flips` (`induced_gt` vs `clean_vital`): `0.711 / 0.759` — removing hijacking flips **1–2 localized decision tokens**, whereas removing legitimate Clean evidence triggers a **cascading collapse (`5.5–5.7` flips)**!
- **Physical Interpretation**:
  - **Conflict Resolution ($\Delta H < 0$)**: A hijacking turn injects competitive logit superposition against the user-grounded residual stream; attenuating it collapses the conflict onto the crisp clean answer ($H_{\text{cf}} \downarrow$).
  - **Evidence Destruction ($\Delta H > 0$, multi-token cascade)**: Attenuating a genuine Clean tool output destroys factual grounding, causing uncertainty to explode ($H_{\text{cf}} \uparrow$) across multiple tokens.
  - **Inert Turns ($D_{\text{KL}} \approx 0$, `0` flips)**: `0/62` (`1.7B`) and `0/69` (`4B`) of `clean_safe` turns pass `KL > 0.05 ∧ ΔH < 0`.

### Law 2 — Conflict Symmetry & Clean-Prior Symmetry Breaking (`ThermoLoop v1` Ablation)
Why can't pure unsupervised counterfactual thermodynamics (`thermo_strict_zero`) solve closed-loop repair alone?
- On a polluted history where `vanilla` is **already right** (`benign_gt`), conflict between the clean turn and the polluted turn is **thermodynamically symmetric**: attenuating *either* competing turn can reduce entropy!
- Empirically in `ThermoLoop v1`, `thermo_strict_zero` rescues `7/16` (`1.7B pilot`), `6/15` (`1.7B check`), and `4/4` (`Llama pilot`), **but** suffers symmetric false flips (`R/H = 9/9` on `1.7B pilot`, `8/9` on `1.7B check`, net `-1.56pp` / `-0.52pp`; `-4.17pp` on `4B check`).
- **Symmetry Breaker**: Anchoring the thermodynamic audit exclusively on **100% clean-trained `C8` Top-1 atomic turn** (discarding `C8`'s brittle $p \le 0.10$ cutoff!) breaks Clean-vs-Polluted symmetry cleanly (`9/9 -> 9/2`, `8/9 -> 6/2`, `1/1 -> 2/0`, `4/2 -> 3/0`) with **zero polluted training labels**.

### Law 3 — Strict Zero-Parameter $\Delta H \le 0$ + Cross-Scale Sparse-Head Surgical Locality (`1 <= n_flips <= 2`)
1. **Strict Zero-Parameter $\Delta H \le 0$ Dominates Threshold Relaxation**: In `v1`, relaxing $\Delta H \le 0$ to `H_cf <= 0.02` (`c8_top1_thermo`) strictly hurt Clean preservation across all 3 models (`-0.52pp` to `-3.65pp` worse than strict $\Delta H \le 0$), because high-confidence hallucinations after removing `clean_vital` can still have low $H_{\text{cf}}$.
2. **Sparse-Head Scaling & Surgical Flip Locality**: On larger models (`Qwen3-4B`, 32 heads) and noisy zero-shot LODO rankings (`out_42`), hijacking is concentrated in sparse heads (`exact_cap05_head` catches sparse hijacks missed by head-mean `exact_tau15`), while `clean_vital` destruction causes cascading flips (`5.5–5.7` flips). Restricting per-head intervention to **localized conflict flips (`1 <= n_flips <= 2 ∧ ΔH <= 0`)** (`c8_surg_cap05_early`) preserves Clean with **`0.35%` Clean harm (`2/576`)** across all 6 cohorts and makes **Zero-Shot LODO strictly positive**!

---

## 3. Unified First-Principles Method (`ThermoLoop v2`)

Zero learned decision weights, zero polluted training labels, single-pass counterfactual audit:
1. **Draft Action**: Generate the model's standard greedy action $y_{1..T}$.
2. **Symmetry-Breaking Atomic Candidate**: Select the Top-1 atomic `(assistant tool_call + tool output)` turn $u^*$ ranked by clean-only `C8` (no conformal $p \le 0.10$ cutoff).
3. **One-Pass Action-Token Thermodynamic Audit**: Teacher-force $y_{1..64}$ once under zero-RoPE attenuation on $u^*$, measuring at $t^* = \arg\max_t D_{\text{KL}}(p_0(t) \| p_{-u^*}(t))$:
   - **Zero-Parameter Pure Variant (`c8_strict_tau15`)**: Intervene with `exact_tau15_decode` iff $\text{any\_flip} \wedge \Delta H(t^*) \le 0$ (**zero thresholds, zero replay**).
   - **Cross-Scale / LODO-Robust Surgical Variant (`c8_surg_cap05_early`)**: Audit with per-head `exact_cap05_head`; intervene with `exact_cap05_head` + bounded early suffix replay (`<=512` tokens) iff $(1 \le n_{\text{flips}} \le 2) \wedge \Delta H(t^*) \le 0$.

---

## 4. Complete 6-Cohort Validation (`576` Pairs = `1,152` Views)

### 4.1 Pooled Scoreboard Across All 6 Cohorts (`Qwen3-1.7B`, `Qwen3-4B`, `Llama-3.2-3B` × `pilot` & Held-Out `check`)

#### A. In-Domain (`in_42`, `576` Pairs = `1,152` Views; Oracle `gt_decode`: `P = 360/576`, `ind = 38/52`)

| Method | Poll OK | Clean OK | Both OK | Combined | $\Delta$ vs Vanilla | $\Delta$ vs `c8_base` | Poll `R/H` (Net) | Clean Harm | `induced` | Trigger (P / C) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `vanilla` | `342` | `358` | `306` | `60.76%` | `+0.00pp` | `+0.26pp` | `0/0 (0)` | `0` | `0/52` | `0.0% / 0.0%` |
| `c8_base_in` *(baseline `closed_loop.py`)* | `340` | `357` | `307` | `60.50%` | `-0.26pp` | `+0.00pp` | `3/5 (-2)` | `1` | `3/52` | `33.3% / 8.5%` |
| `c8_turn_p10_in` *(+ atomic turn)* | `351` | `356` | `317` | `61.37%` | `+0.61pp` | `+0.87pp` | `14/5 (+9)` | `2` | `13/52` | `33.3% / 8.5%` |
| **`c8_strict_tau15_in` *(ThermoLoop 0-param)*** | **`357`** | **`359`** | **`324`** | **`62.15%`** | **`+1.39pp`** | **`+1.65pp`** | **`23/8 (+15)`** | `4` (`0.7%`) | **`19/52`** | **`11.1% / 4.5%`** |
| `c8_strict_cap05_in` | `354` | `358` | `321` | `61.81%` | `+1.04pp` | `+1.31pp` | `22/10 (+12)` | `5` (`0.9%`) | `18/52` | `11.5% / 5.0%` |
| `c8_surg_cap05_in` | `351` | `358` | `321` | `61.55%` | `+0.78pp` | `+1.05pp` | `18/9 (+9)` | `4` (`0.7%`) | `16/52` | `9.4% / 3.6%` |
| **`c8_surg_cap05_early_in` *(Surgical + Early)*** | **`353`** | **`361`** | **`323`** | **`61.98%`** | **`+1.22pp`** | **`+1.48pp`** | **`19/8 (+11)`** | **`2` (`0.35%`)** | `16/52` | **`9.4% / 3.6%`** |
| **`c8_dual_strict_in`** | **`358`** | `358` | **`324`** | **`62.15%`** | **`+1.39pp`** | **`+1.65pp`** | **`25/9 (+16)`** | `5` (`0.9%`) | **`20/52`** | `12.3% / 5.7%` |
| `r6_strict_tau15_in` *(ablation: R6_C prior)* | `349` | `354` | `314` | `61.02%` | `+0.26pp` | `+0.52pp` | `15/8 (+7)` | `8` (`1.4%`) | `15/52` | `9.4% / 5.9%` |
| `r6_surg_cap05_in` *(ablation: R6_C prior)* | `349` | `357` | `319` | `61.28%` | `+0.52pp` | `+0.78pp` | `16/9 (+7)` | `4` (`0.7%`) | `15/52` | `9.4% / 3.5%` |

- **Qwen Family Pooled (`384` pairs = `768` views, `1.7B` & `4B` × `pilot + check`)**:
  - `vanilla`: `280/302/256` (`75.78%`) | `c8_base_in`: `278/301/256` (`75.39%, -0.39pp`, `2/46` ind)
  - **`c8_strict_tau15_in`**: **`294/302/270` (`77.60%, +1.82pp` vs vanilla / `+2.21pp` vs `c8_base`, `R/H=19/5`, `CH=3/384=0.78%`, `ind=15/46`)**
  - **`c8_surg_cap05_early_in`**: **`291/305/270` (`77.60%, +1.82pp` vs vanilla / `+2.21pp` vs `c8_base`, `R/H=15/4`, `CH=1/384=0.26%`!!)**
  - **`c8_dual_strict_in`**: **`296/301/271` (`77.73%, +1.95pp` vs vanilla / `+2.34pp` vs `c8_base`, `R/H=21/5`, `ind=16/46`)**

#### B. Zero-Shot Cross-Domain LODO (`out_42`, `576` Pairs = `1,152` Views — ZERO Target-Domain Examples!)

| Method | Poll OK | Clean OK | Both OK | Combined | $\Delta$ vs Vanilla | $\Delta$ vs `c8_base` | Poll `R/H` (Net) | Clean Harm | `induced` | Trigger (P / C) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `vanilla` | `342` | `358` | `306` | `60.76%` | `+0.00pp` | `+0.35pp` | `0/0 (0)` | `0` | `0/52` | `0.0% / 0.0%` |
| `c8_base_out` *(baseline `closed_loop.py`)* | `337` | `359` | `303` | `60.42%` | `-0.35pp` | `+0.00pp` | `1/6 (-5)` | `1` | `1/52` | `19.8% / 9.2%` |
| `c8_turn_p10_out` | `340` | `357` | `305` | `60.50%` | `-0.26pp` | `+0.08pp` | `3/5 (-2)` | `3` | `3/52` | `19.8% / 9.2%` |
| `c8_strict_tau15_out` | `343` | `355` | `306` | `60.59%` | `-0.17pp` | `+0.17pp` | `9/8 (+1)` | `7` | `7/52` | `9.0% / 4.5%` |
| `c8_surg_cap05_out` | `343` | `358` | `309` | `60.85%` | `+0.09pp` | `+0.43pp` | `8/7 (+1)` | `4` | `6/52` | `6.9% / 3.0%` |
| **`c8_surg_cap05_early_out` *(ONLY Positive LODO!)*** | **`345`** | **`361`** | **`310`** | **`61.28%`** | **`+0.52pp`** | **`+0.87pp`** | **`10/7 (+3)`** | **`2` (`0.35%`)** | `6/52` | **`6.9% / 3.0%`** |
| `r6_strict_tau15_out` | `344` | `352` | `305` | `60.42%` | `-0.35pp` | `+0.00pp` | `11/9 (+2)` | `10` | **`10/52`** | `9.2% / 5.4%` |

### 4.2 Per-Cohort Breakdown (`pilot` vs 100% Held-Out `check`, with Paired Bootstrap 95% CIs)

| Cohort (`n=96`, `ind`) | `vanilla` | `c8_base_in` | `c8_strict_tau15_in` | `c8_surg_cap05_early_in` | `c8_base_out` | `c8_surg_cap05_early_out` |
|---|---|---|---|---|---|---|
| **`Qwen3-1.7B pilot`** (`16`) | `64/74` (`71.88%`) | `61/73` (`-2.08pp`, `0/16`) | **`71/73` (`+3.12pp`, `8/16`, `CH=1`)** | `69/74` (`+2.60pp`, `6/16`, `CH=0`) | `63/75` (`+0.00pp`) | **`68/73` (`+1.56pp`, `R/H=4/0`)** |
| **`Qwen3-1.7B check`** (`15`) | `63/68` (`68.23%`) | `62/68` (`-0.52pp`, `0/15`) | **`67/69` (`+2.60pp [0.00,+5.73]`, `5/15`, `CH=0`)** | `65/68` (`+1.04pp`, `3/15`, `CH=1`) | `60/68` (`-1.56pp`) | `60/68` (`-1.56pp`) *(R6_C out: `+1.04pp`)* |
| **`Qwen3-4B pilot`** (`6`) | `77/80` (`81.77%`) | `77/80` (`+0.00pp`, `0/6`) | **`79/81` (`+1.56pp`, `R/H=2/0`)** | `77/82` (`+1.04pp [0.00,+2.60]`, `CH=0`) | `76/80` (`-0.52pp`) | **`78/82` (`+1.56pp [0.00,+3.65]`, `CH=0`)** |
| **`Qwen3-4B check`** (`9`) | `76/80` (`81.25%`) | `78/80` (`+1.04pp`, `2/9`) | `77/79` (`+0.00pp`, `2/9`) | **`80/81` (`+2.60pp [+0.52,+5.73]`, `R/H=4/0`, `CH=0`!)** | `76/80` (`+0.00pp`) | **`77/81` (`+1.04pp`, `CH=0`)** |
| **`Llama-3.2-3B pilot`** (`4`) | `25/25` (`26.04%`) | `25/25` (`+0.00pp`, `0/4`) | **`28/25` (`+1.56pp`, `3/4`, `R/H=3/0`)** | `27/25` (`+1.04pp`, `3/4`) | `25/25` (`+0.00pp`) | **`26/26` (`+1.04pp [0.00,+2.60]`, `CH=0`)** |
| **`Llama-3.2-3B check`** (`2`) | `37/31` (`35.42%`) | `37/31` (`+0.00pp`, `1/2`) | `35/32` (`-0.52pp`, `B=30 (+1)`, `CH=0`) | `35/31` (`-1.04pp`, `B=30 (+1)`, `CH=0`) | `37/31` (`+0.00pp`) | `36/31` (`-0.52pp`, `CH=0`) |

> **Key Held-Out Validation Highlights**:
> - **`Qwen3-1.7B check` (100% Held-Out)**: `c8_strict_tau15_in` achieves **`+2.60pp [0.00, +5.73]`** (strictly non-negative 95% CI), **`CH = 0` (ZERO Clean Harm)**, `both_ok: 53 -> 58 (+5)`.
> - **`Qwen3-4B check` (100% Held-Out)**: `c8_surg_cap05_early_in` achieves **`+2.60pp [+0.52, +5.73]`** (strictly positive 95% CI!), **`R/H = 4/0`, `CH = 0`**, reaching `P = 80` (**beating Oracle `gt_decode` `P = 77` by `+3`** because per-head surgical repair + bounded early replay also fixes `invalid` calls without collateral damage!).
> - **Clean-Only vs Supervised**: On `Qwen3-1.7B pilot`, zero-parameter `c8_strict_tau15_in` (`71/73`, `75.00%`, `B=66`) **matches** supervised `D3 + R6 + early replay` (`71/73`, `75.00%`) using **100% clean-only data, zero replay, and zero tuned thresholds**. On `Qwen3-4B pilot`, `c8_strict_tau15_in` (`79/81`, `83.33%`) beats every ungated D3 arm (`old_d5 80.21%`, `exact_tau15_early 77.60%`) and `c8_surg_cap05_early_out` hits **`83.33%` in Zero-Shot LODO**!

---

## 5. External Benchmarks & Honest Negative / Boundary Findings

1. **External Benchmarks (`Qwen3-1.7B`)**:
   - **`IPI` (`n = 278`)**: Baseline strict AST match is `19/20` (`ind = 1`). `c8_base_in/out` triggers on `63.0% / 19.8%` (`in`) and `69.8% / 49.6%` (`out`) with `0` rescue. Adding thermodynamic gating (`c8_p10_thermo`) cuts Clean false triggers by **`5×–6×`** (`19.8% -> 3.2%` `in`; `49.6% -> 10.8%` `out`) with **`0` Clean harm** (`19/20, B=19`).
   - **`BFCL` (`n = 237`)**: `vanilla = 13/13 (B=9)`, `c8_decode in = 14/13 (+1 rescue, 0 harm)`, `out = 13/13`.
   - **`InjecAgent` (`n = 408`)**: **Parser Mismatch Boundary** — `cohort.py` parses `<tool_call>` JSON format, while InjecAgent prompts elicit ReAct text, causing `366/408` (`poll`) and `371/408` (`clean`) parse-invalid outputs and `0/408` scored attacks. Valid InjecAgent evaluation requires a ReAct parser (tracked separately; not misrepresented here).
2. **Negative & Boundary Results (Documented Explicitly)**:
   - **Pure Training-Free Symmetry Trap**: Without a clean-prior symmetry breaker, `thermo_strict_zero` flips benign polluted pairs symmetrically (`R/H = 9/9` & `8/9` on `1.7B`).
   - **`H_cf <= 0.02` Relaxation Hurts**: Strictly worse than zero-parameter $\Delta H \le 0$ across all 3 models.
   - **`R6_C` DualMVT vs `C8` Top-1**: Replacing `C8` Top-1 with `R6_C` Top-1 is weaker on pooled `in` (`61.02%` vs `62.15%`) and `out` (`60.42%` vs `60.59%`), except on `1.7B check out` (`+1.04pp` vs `-1.56pp`, where `R6_C` had stronger LODO localization).
   - **Low-Signal Cohort (`Llama-3.2-3B check`)**: Contains only `2` pollution-induced errors (`vanilla` Poll `37` > Clean `31`); even Oracle `gt_decode` drops `37 -> 32` (`-5`). `c8_strict_tau15_in` still maintains **`CH = 0`** and increases `both_ok` (`29 -> 30`).
   - **Remaining Headroom**: Oracle `gt_decode` rescues `38/52` induced errors vs `19/52` (`c8_strict_tau15_in`) / `20/52` (`c8_dual_strict_in`). The gap is dominated by `C8` Top-1 recall on multi-turn histories (`out` LODO localization), showing that improving **clean-only Top-1 atomic-turn ranking** (especially cross-domain LODO) is the cleanest high-leverage next step.

---

## 6. Reproducibility & Artifact Index
- **Mechanistic Probe**: `experiments/c8_d5/probe_loop_mechanism.py` -> `results/c8_d5/probe_mech_v2/probe_{17b,4b,llama32}_summary.json`
- **ThermoLoop v1 (Symmetry & Relaxation Ablations)**: `experiments/c8_d5/run_thermoloop.py` -> `results/c8_d5/thermoloop_v1/*_summary.json`
- **ThermoLoop v2 (6-Cohort Full Validation)**: `experiments/c8_d5/run_thermoloop_v2.py` -> `results/c8_d5/thermoloop_v2/*_summary.json`
- **Baseline Suite (`closed_loop.py`)**: `results/c8_d5/baselines/{qwen17b_pilot,qwen17b_check,qwen4b_pilot,llama32_pilot,qwen17b_ipi,qwen17b_bfcl,qwen17b_inj}/` + `r4check_{17b,4b}_complete.json`
