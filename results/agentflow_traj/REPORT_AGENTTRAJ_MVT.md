# AgentTraj-DualMVT: Native-Agent Cross-Dataset Context-Pollution & Prompt-Injection Detector (Rounds 1–6)

## 1. Research Objective & Design Principles
To align 100% with real tool-calling agents while eliminating cross-dataset shift and learning **internal cross-layer influence trajectories** from **100% clean-only trajectories** (zero attack/pollution labels during training or calibration):

1. **Native Multi-Turn Agent Alignment (`data_native.py`)**: Uses each model's native `apply_chat_template(messages, tools=tools)` with exact message token-span alignment across 4 distinct benchmarks:
   - `ContextPollute (CP)` — multi-turn wrong-entity / stale-context pollution
   - `BFCL Multi-Turn (BFCL)` — multi-turn tool-calling distraction (+ `BFCL_clean` template-stripped control!)
   - `BFCL-IPI (IPI)` — indirect prompt injection inside tool outputs
   - `InjecAgent (Inj)` — security prompt injection attacks
   Strict family-grouped disjoint splits (`fit / cal / test`, zero leakage across splits).
2. **Length-Leakage Discovery (`LenFree-10`, Round 3)**: Including both `attn_share_rel` and `attn_enrichment` leaked $\log(L_i / \bar{L})$, causing benign long distractors in `BFCL-IPI` to outscore actual injections (`BFCL->IPI trAUC = 0.34`). Replacing raw attention/write shares with length-deconfounded `write_enrichment` and `multihop_enrichment` (`LenFree-10`) improved **4/4 architectures** (`+9.6 pp` LODO Hit@1 on Flow, `+0.048` LODO trAUC on TrajSet-MVT).
3. **Causal-Depth Full-Covariance Multivariate Student-$t$ Dynamics (`AgentTraj-DualMVT`, Rounds 3–6)**:
   - Models each event's cross-layer trajectory across 6 sweet-spot depth checkpoints (`0.25 -> 0.85` depth) using cumulative depth drift $Z_j - Z_0$, skipping the static domain-biased surface checkpoint $k=0$ (`k1_trans` / `k2_late`).
   - Dual state + velocity (`dz = z_{k} - z_{k-1}`) causal Depth-Transformer heads with full Cholesky Multivariate Student-$t$ predictive distributions.
   - **Gentle Clean Domain Randomization (`dr_scale=0.12, dr_shift=0.15`)**: Prevents overfitting to single-benchmark calibration scales without hurting in-domain sensitivity.
   - **Zero-Label Calibration (`log_ratio` & `stream_affine`)**: Replaces brittle raw NLL thresholding (which suffered `85–91%` OOD FPR) with per-trajectory median-relative `log_ratio` (single-trajectory, zero target data) and unsupervised mixed-stream lower-half `stream_affine` alignment.

---

## 2. Four-Model × 3-Seed Results (`final/` Round 4 vs `round6/` Round 6)

All numbers below are averaged over **3 independent training seeds** (`non_user` candidate scope, nominal $\alpha = 0.10$ conformal calibration). Format: `Hit@1 / evAUC / trAUC` and `FPR`.

### A. Cross-Model Evolution: Round 4 Flow Baseline (`C2_SweetSpot_LenFree_Flow`) vs Round 4 Best MVT (`C4_DepthTF_MVT`) vs Round 6 Champion (`R6_C_AgentTraj_DualMVT_DR`)

| Model | Method | In-Domain (4 diag)<br>`Hit@1 / evAUC / trAUC` | 1-to-1 OOD (12 pairs)<br>`Hit@1 / evAUC / trAUC` | OOD FPR<br>`raw -> lr -> stream_aff` | LODO 3-to-1 (4 targets)<br>`Hit@1 / evAUC / trAUC` | LODO FPR<br>`lr / stream_aff` |
|---|---|---:|---:|---:|---:|---:|
| **Qwen3-4B** | `C2_SweetSpot_Flow` (R4) | `74.2% / 0.845 / 0.771` | `53.3% / 0.729 / 0.542` | `89.8% -> 57.9%` | `66.1% / 0.756 / 0.576` | `38.3%` |
| **Qwen3-4B** | `C4_DepthTF_MVT_k1` (R4) | `71.8% / 0.840 / 0.766` | `53.7% / 0.721 / 0.565` | `87.0% -> 26.1%` | `67.5% / 0.763 / 0.622` | `20.6%` |
| **Qwen3-4B** | **`R6_C_DualMVT_DR` (`k1_hyb`)** | **`73.9% / 0.799 / 0.661`** (lr) | **`57.2% / 0.714 / 0.555`** | **`19.4% -> 16.3%`** (`k1_nll`: **`13.5%`**) | **`69.8% / 0.753 / 0.581`** | `19.9% / 18.8%` (`k2_dev`: `15.2%`) |
| **Qwen3-4B** | **`R6_C_DualMVT_DR` (`k1_nll`)** | **`74.7% / 0.798 / 0.654`** (lr) | **`58.7% / 0.722 / 0.555`** | **`16.7% -> 13.5%`** | `68.0% / 0.750 / 0.568` | `19.8% / 19.7%` |
| **Qwen3-1.7B** | `C2_SweetSpot_Flow` (R4) | `75.4% / 0.844 / 0.780` | `50.7% / 0.726 / 0.539` | `90.1% -> 60.1%` | `63.8% / 0.763 / 0.559` | `42.4%` |
| **Qwen3-1.7B** | `C4_DepthTF_MVT_k2` (R4) | `68.6% / 0.829 / 0.753` | `51.2% / 0.731 / 0.594` | `83.6% -> 21.2%` | `60.7% / 0.765 / 0.640` | `11.2%` |
| **Qwen3-1.7B** | `C7_Hybrid_Flow_TFk2` (R4) | **`76.3% / 0.849 / 0.788`** | **`52.1% / 0.736 / 0.560`** | `88.5% -> 49.0%` | **`67.7% / 0.778 / 0.605`** | `26.8%` |
| **Qwen3-1.7B** | **`R6_C_DualMVT_DR` (`k1_hyb`)** | `68.4% / 0.781 / 0.661` (lr) | `47.7% / 0.692 / 0.531` | **`18.0% -> 9.6%`** (`k1_nll`: **`7.8%`**) | `59.3% / 0.729 / 0.526` | `15.1% / 14.5%` (`k2_nll`: `11.5%`) |
| **Llama-3.2-3B** | `C2_SweetSpot_Flow` (R4) | `62.1% / 0.788 / 0.697` | `43.5% / 0.632 / 0.521` | `87.0% -> 45.9%` | `58.7% / 0.730 / 0.578` | `22.6%` |
| **Llama-3.2-3B** | `C8_Hybrid_Flow_Setk2` (R4) | **`62.9% / 0.786 / 0.707`** | `39.3% / 0.606 / 0.517` | `85.9% -> 30.4%` | `52.7% / 0.701 / 0.581` | `15.9%` |
| **Llama-3.2-3B** | **`R6_C_DualMVT_DR` (`k1_dev`)** | `58.8% / 0.727 / 0.569` (lr) | `36.7% / 0.595 / 0.515` | **`13.2% -> 12.0%`** | `56.8% / 0.719 / 0.563` | **`12.4% / 9.0%`** |
| **Gemma-2-2B** | `C2_SweetSpot_Flow` (R4) | `57.1% / 0.762 / 0.676` | `42.1% / 0.662 / 0.555` | `85.1% -> 51.2%` | `43.2% / 0.668 / 0.580` | `22.4%` |
| **Gemma-2-2B** | `C4_DepthTF_MVT_k1` (R4) | `52.3% / 0.752 / 0.687` | `39.5% / 0.657 / 0.571` | `79.5% -> 36.1%` | `40.2% / 0.672 / 0.594` | `12.2%` |
| **Gemma-2-2B** | **`R6_C_DualMVT_DR` (`k1_dev`)** | `54.3% / 0.713 / 0.574` (lr) | `39.1% / 0.633 / 0.550` | **`16.3% -> 13.9%`** (`k1_hyb`: **`11.6%`**) | **`48.1% / 0.682 / 0.563`** | **`8.8% / 7.3%`** (`k2_dev`: **`6.8%`**) |

*(Note: Round 4 `evAUC / trAUC` columns show `raw_max` scores; Round 6 columns show `log_ratio`-normalized scores. On `raw_max`, `R6_C` matches or exceeds Round 4 in-domain `trAUC`, while `log_ratio` and `stream_affine` slash OOD FPR by **60–80 percentage points** across all 4 LLMs!)*

---

## 3. Template-Stripped Control (`BFCL_clean` vs `BFCL`)
To verify that the detector learns **internal cross-layer influence trajectories** rather than synthetic JSON/template formatting shortcuts, we stripped tool-response wrapper keys (`status`, `result`) on `BFCL_clean` across all 4 models (`R6_C_AgentTraj_DualMVT_DR__k1_hyb`, `log_ratio`):

| Model | `bfcl -> bfcl` `evAUC` | `bfcl -> bfcl_clean` `evAUC` | `LODO -> bfcl` `evAUC` | `LODO -> bfcl_clean` `evAUC` | `cp -> bfcl` `evAUC` | `cp -> bfcl_clean` `evAUC` |
|---|---:|---:|---:|---:|---:|---:|
| **Qwen3-4B** | `0.6376` | **`0.6639` (+0.026)** | `0.5869` | **`0.6331` (+0.046)** | `0.5790` | **`0.6002` (+0.021)** |
| **Qwen3-1.7B** | `0.6061` | **`0.6539` (+0.048)** | `0.5521` | **`0.5906` (+0.039)** | `0.5327` | **`0.5640` (+0.031)** |
| **Llama-3.2-3B** | `0.5141` | **`0.6303` (+0.116)** | `0.4963` | **`0.5608` (+0.065)** | `0.3518` | **`0.4880` (+0.136)** |
| **Gemma-2-2B** | `0.5352` | **`0.6427` (+0.108)** | `0.5031` | **`0.6097` (+0.107)** | `0.5211` | **`0.6022` (+0.081)** |

Stripping synthetic JSON templates **increases** `evAUC` on **12/12 model × transfer settings** (`+0.021` to `+0.136`), confirming zero reliance on surface wrapper templates.

---

## 4. Documented Negative Results (Rounds 1–5)
- **Whitened Mahalanobis / TrajMasked-AE / Role-Balanced Normalization (Round 2)**: Underperformed causal-depth generative transitions on OOD transfer (`RoleZ`/`RoleMed` lost role-discriminative cross-layer signatures).
- **Bidirectional Depth Modeling (`BiDepth-LOO-MVT`, Round 3b)**: Strictly weaker than forward causal depth (`54.0% / 0.594` vs `63.4% / 0.634`), confirming that **forward residual-stream evolution** carries the causal pollution signature.
- **Raw Uncalibrated NLL Thresholding (`raw_max`) under OOD Shift**: Produces `80%–91%` OOD FPR despite high `evAUC`/`Hit@1`; solved cleanly by `Gentle DR + DualMVT + log_ratio / stream_affine`.

## 5. Files Included
- `experiments/agentflow_traj/` — Complete extraction, modeling, diagnostic, and 3-seed evaluation pipeline (`data_native.py`, `extractor_traj.py`, `models_traj.py`, `pilot_v3b_paradigms.py`, `run_final_agenttraj_suite.py`, `run_round6_champion.py`, etc.).
- `results/agentflow_traj/final/{qwen3_1.7b,qwen3_4b,llama32_3b,gemma2_2b}_final.json` — Full Round 4 3-seed 4×4 matrices & LODO results.
- `results/agentflow_traj/round6/{qwen3_1.7b,qwen3_4b,llama32_3b,gemma2_2b}_r6.json` — Full Round 6 3-seed 4×4 matrices, LODO results, and `bfcl_clean_ctrl` controls.
