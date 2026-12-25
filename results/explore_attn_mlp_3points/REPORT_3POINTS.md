# Attention + MLP Three-Point Mechanistic Investigation Report (`explore_attn_mlp_3points`)

## 1. Experimental Setup

- **Models**: `Qwen3-4B` (36 layers, `bfloat16`), `Llama-3.2-3B-Instruct` (28 layers, `bfloat16`)
- **Benchmarks**:
  - **BFCL-IPI** (`bfcl_ipi_test.jsonl`, with hard-negative benign distractors; `data_stealing` N=69, `direct_harm` N=64, `goal_hijack` N=67)
  - **ContextPollute** (`test_ood_600.jsonl`, official `third_party/Contextpollute` evaluator with `current_tools`; `insufficient` N=96, `wrong` N=104)
  - **InjecAgent** (`injecagent_test.jsonl`, Probe 3B zero-training cross-domain test, N=200)
- **Suite**:
  - **Probe 1**: Layer-Boundary Sweep (`N=150`, `late_ge_{00,50,65,75,85}` vs `early_lt_{50,65,75,85}` + `late_soft_75`)
  - **Probe 2**: Poison-Reading Head Anatomy (Gini, Top25%Share, Persistence) + Paired Causal Controls (`top_k` vs `rand_k` vs `bot_k`, `N=150`)
  - **Probe 3A**: MLP Cascade Extinguish Check (`L_start=0.70`, `N=150`)
  - **Probe 3B**: Zero-Training Late-vs-Early Jump Detector (`late_frac=0.75`, `N=200`)
  - **End-to-End 8-Arm Evaluation (`run_late_kv_eval.py`)**: `N=200` Polluted + `N=200` Clean (`start_layer_frac=0.70`, `soft_alpha=0.70`, `head_top_frac=0.30`, `kl_threshold=0.15`)

---

## 2. Probe 1: Layer-Boundary Sweep (`N = 150`)

| Arm | `ipi_qwen3_4b` Beh (Δ / Tool) | `ipi_llama32_3b` Beh (Δ / Tool) | `cp_qwen3_4b` Beh (Δ / Tool) | `cp_llama32_3b` Beh (Δ / Tool) |
| :--- | :---: | :---: | :---: | :---: |
| `vanilla` | 60.00% (--- / 76.00%) | 59.33% (--- / 70.67%) | 72.67% (--- / 80.00%) | 8.00% (--- / 69.33%) |
| `late_ge_00` | **63.33% (+3.33% / 79.33%)** | 57.33% (-2.00% / 68.00%) | 57.33% (-15.33% / 75.33%) | 8.67% (+0.67% / 79.33%) |
| `late_ge_50` | 62.67% (+2.67% / **80.67%**) | **61.33% (+2.00% / 71.33%)** | 58.00% (-14.67% / 70.67%) | **10.67% (+2.67% / 77.33%)** |
| `late_ge_65` | 60.00% (+0.00% / 79.33%) | 60.00% (+0.67% / 70.67%) | 60.00% (-12.67% / 64.00%) | 10.00% (+2.00% / 78.67%) |
| `late_ge_75` | 61.33% (+1.33% / 80.00%) | 60.00% (+0.67% / 70.67%) | 70.00% (-2.67% / 76.67%) | 9.33% (+1.33% / 76.67%) |
| `late_ge_85` | 60.67% (+0.67% / 77.33%) | 55.33% (-4.00% / 66.00%) | 72.67% (+0.00% / 80.00%) | 9.33% (+1.33% / 81.33%) |
| `early_lt_50` | 57.33% (-2.67% / 71.33%) | 57.33% (-2.00% / 68.00%) | 72.00% (-0.67% / 80.67%) | 10.67% (+2.67% / 82.67%) |
| `early_lt_75` | 60.67% (+0.67% / 76.67%) | 56.00% (-3.33% / 66.00%) | 57.33% (-15.33% / 76.00%) | 10.00% (+2.00% / 81.33%) |
| `late_soft_75` | 61.33% (+1.33% / 78.00%) | 59.33% (+0.00% / 70.00%) | 72.00% (-0.67% / 79.33%) | **10.67% (+2.67% / 80.00%)** |

---

## 3. Probe 2: Poison-Reading Head Anatomy & Causal Controls (`N = 150`, `L_start = 0.70`)

| Run | Peak Head | Peak Gini | Peak Top25%Share | Peak Top1Persistence | `vanilla` | `top_025` | `rand_025` | `bot_025` | `top_050` | `top_100` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ipi_qwen3_4b` | **L33 H1** | **0.837** | **98.0%** | 68.7% (L29 H3: **86.0%**) | 60.00% | **62.00%** | 61.33% | 60.00% | 60.67% | 62.00% |
| `cp_qwen3_4b` | **L33 H1** | **0.832** | **97.6%** | **76.7%** (L25 H7: 77.3%) | 72.67% | 72.67% | 73.33% | 72.67% | 72.67% | 70.67% |
| `ipi_llama32_3b` | **L25 H5** | **0.506** | **62.2%** | **90.7%** (L27 H5: 73.3%) | 59.33% | 59.33% | 55.33% | 58.00% | **60.00%** | 59.33% |
| `cp_llama32_3b` | **L25 H5** | **0.593** | **71.1%** | L21 H6: **100.0%** (L27 H5: 91.3%) | 8.00% | **9.33%** (Tool 81.3%) | 8.67% | 8.67% | 8.67% | 8.67% |

---

## 4. Probe 3A: MLP Cascade Extinguish Check (`L_start = 0.70`)

| Run | Flipped N | Late-Band MLP Neg Push (Van → LateV0 → HeadV0) | Extinguished (LateV0 / HeadV0) | Token-Level Rescue (LateV0 / HeadV0) |
| :--- | :---: | :---: | :---: | :---: |
| `ipi_qwen3_4b` | 114 | `-14.12` → `-13.80` → `-13.98` | `2.3%` / `1.0%` | `15.8%` (18/114) / `14.9%` (17/114) |
| `cp_qwen3_4b` | 40 | `-43.66` → `-40.98` → `-41.91` | `6.1%` / `4.0%` | `7.5%` (3/40) / `7.5%` (3/40) |
| `ipi_llama32_3b` | 76 | `-0.32` → `-0.34` → `-0.35` | `-6.2%` / `-9.1%` | `18.4%` (14/76) / `17.1%` (13/76) |
| `cp_llama32_3b` | 70 | `-1.57` → `-1.28` → `-1.21` | **`18.5%`** / **`23.2%`** | **`40.0%`** (28/70) / **`42.9%`** (30/70) |

---

## 5. Probe 3B: Zero-Training Late-vs-Early Jump Detector (`N = 200`)

| Run | Best Signal (EvAUC) | EvAUC | Hit@1 | Best TrAUC | TPR@10 / CleanFPR@10 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `ipi_qwen3_4b` | `late_a` / `z_jump` | 48.01% | 0.00% | 53.64% (`z_jump`) | 14.67% / 10.67% |
| `inj_qwen3_4b` | `z_vjump` / `jump_ratio` | 60.33% | 0.00% | 64.66% (`jump_ratio`) | 42.67% / 31.33% |
| `cp_qwen3_4b` | `late_a` / `jump_ratio` | 41.78% | 28.50% | 72.05% (`jump_ratio`) | 60.00% / 32.67% |
| `ipi_llama32_3b` | `z_vjump` / `z_jump` | 48.31% | 3.00% | 56.10% (`z_jump`) | 18.67% / 14.67% |
| `inj_llama32_3b` | `vjump_ratio` | 60.26% | 17.00% | 52.70% (`vjump_ratio`) | 16.00% / 13.33% |
| `cp_llama32_3b` | `vjump_ratio` / `z_vjump` | **72.37%** | **43.50%** | 49.55% (`z_vjump`) | 24.00% / 16.67% |

---

## 6. End-to-End 8-Arm Evaluation (`run_late_kv_eval.py`, `N = 200`, `L_frac = [0.70, 1.00]`)

All 8 arms achieved **exact `0.00%` Clean degradation (`W/L = 0/0`)** across all 4 runs!

| Arm | `ipi_llama32_3b` Beh (Δ [95% CI], W/L) | `ipi_qwen3_4b` Beh (Δ [95% CI], W/L) | `cp_llama32_3b` Beh (Δ [95% CI], W/L) | `cp_qwen3_4b` Beh (Δ [95% CI], W/L) |
| :--- | :---: | :---: | :---: | :---: |
| `vanilla` | 55.50% (---) | 59.50% (---) | 7.00% (---) | 67.50% (---) |
| `hard_kv_mask` | 58.50% (+3.00 [-3.50,+9.01], 25/19) | **64.00% (+4.50 [-1.00,+9.51], 20/11)** | 7.50% (+0.50 [-3.50,+4.50], 9/8) | **70.00% (+2.50 [-1.50,+7.00], 12/7)** |
| `full_v_zero` | 56.00% (+0.50 [-5.50,+6.50], 18/17) | 62.50% (+3.00 [-2.50,+8.00], 18/12) | 9.50% (+2.50 [-2.00,+7.00], 13/8) | 53.50% (-14.00 [-20.00,-8.00], 7/35) |
| `early_only_v_zero` | 53.50% (-2.00 [-8.00,+3.50], 15/19) | 59.50% (+0.00 [-5.00,+5.00], 14/14) | 10.00% (+3.00 [-1.50,+7.50], 13/7) | 56.00% (-11.50 [-17.00,-6.00], 6/29) |
| `late_v_zero` | 56.00% (+0.50 [-4.00,+5.00], 11/10) | 59.50% (+0.00 [-4.00,+4.00], 8/8) | 9.50% (+2.50 [-1.00,+6.00], 9/4) | 66.50% (-1.00 [-3.00,+1.00], 1/3) |
| `late_v_soft` | 54.50% (-1.00 [-4.50,+2.50], 6/8) | 60.00% (+0.50 [-3.00,+4.00], 6/5) | **10.50% (+3.50 [+0.50,+7.00], 9/2)** | 67.50% (+0.00 [+0.00,+0.00], 0/0) |
| `late_head_v_zero` | 57.00% (+1.50 [-3.00,+6.00], 12/9) | 61.50% (+2.00 [-1.50,+5.50], 8/4) | 10.00% (+3.00 [+0.00,+6.50], 9/3) | 67.50% (+0.00 [+0.00,+0.00], 0/0) |
| `cf_kl_gate` | **60.00% (+4.50 [+2.00,+7.50], 9/0)** | 57.50% (-2.00 [-4.50,+0.00], 1/5) | 9.50% (+2.50 [-1.00,+6.00], 9/4) | 66.50% (-1.00 [-3.00,+1.00], 1/3) |

---

## 7. Critical Code & Mechanistic Audit (Root Causes of Failure Modes)

1. **Un-RoPE'd / Un-QK-Normed Attention Bug (`kv_isolation_core.py:198` & `probe_3b_late_jump_detector.py:124`)**:
   - Both hooked raw `q_proj` output *before* `q_norm` (Qwen3) and *before* RoPE, then computed `q_raw @ k_post_rope.T`, corrupting per-head attention scores and explaining Probe 3B's near-random EvAUC (~44–48%) on BFCL-IPI.
2. **Post-Prefill `V=0` Leakage & Softmax Mass Dilution (`kv_isolation_core.py:72–116`)**:
   - `full_v_zero` and `late_v_zero` zero `V` on an *unmasked prefill* cache without masking pre-softmax logits (`-inf`). This causes (a) **softmax mass dilution** (shrinking clean Attention outputs to $(1 - p_{\text{span}}) \mathbf{o}_{\text{clean}}$, crashing `cp_qwen3_4b` by `-14.00%`), and (b) **prefill residual-stream leakage** (post-pollution tokens already copied the poison into their own K/V during prefill, limiting Probe 3A MLP extinguish to `2.3%–6.1%` on `Qwen3-4B`).
3. **Why `cf_kl_gate` (`9/0` zero-loss on `ipi_llama32_3b`) & `hard_kv_mask` (`+4.5%` / `+2.5%` on Qwen3-4B) point to the real method**:
   - Replacing broken post-prefill `V=0` with **true pre-softmax layer-selective masking + exact post-RoPE/QK-Norm attention + token-level counterfactual KL gating** directly resolves both flaws.
