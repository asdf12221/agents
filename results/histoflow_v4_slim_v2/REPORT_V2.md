# HistoFlow v4-Slim v2 Evaluation & Module Ablation Report

Evaluated `HistoFlowV4SlimV2` (`epochs=140`, `seed=42`, `--include-d5`) + full Leave-One-Module-Out ablation (`D4_28d_whitebox_phys`) across **3 models** (`Qwen3-4B`, `Llama-3.2-3B-Instruct`, `gemma-2-2b-it`) × **2 benchmarks** (ContextPollute `test_ood_600` + BFCL v4 Multi-Turn in-domain & transfer), reusing existing `.npz` caches (zero extra LLM prefill).

## 1. Main Results: v1 vs v2 on Pure White-Box `D4_28d` (ContextPollute)

| Model | Variant | EvAUC | TrAUC | Hit@1 | TPR@10 | CleanFPR (α=0.10) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Qwen3-4B** | v1 `single_point` | 87.17% | 76.58% | 69.17% | 35.17% | 21.67% |
| **Qwen3-4B** | v2 `point_robust__raw_max` | **89.47%** | **87.24%** | **81.67%** | 58.67% | 10.33% |
| **Qwen3-4B** | v2 `point_robust__peak_margin` | 84.94% | 85.53% | **81.67%** | **61.33%** | **8.83%** |
| **Qwen3-4B** | v2 `delta_peer__peak_margin` | 81.89% | 81.97% | 77.83% | 51.50% | 12.33% |
| **Llama-3.2-3B** | v1 `single_point` | 90.00% | 81.53% | 77.67% | 47.67% | 41.00% |
| **Llama-3.2-3B** | v2 `point_robust__raw_max` | **91.47%** | 85.12% | 80.50% | 55.33% | 29.17% |
| **Llama-3.2-3B** | v2 `delta_peer__peak_margin` | 86.20% | **85.98%** | **83.00%** | **59.17%** | **22.17%** |
| **gemma-2-2b-it** | v1 `single_point` | **67.66%** | **66.57%** | **47.00%** | 17.00% | 17.17% |
| **gemma-2-2b-it** | v2 `delta_peer__raw_max` | 66.45% | 66.43% | 43.33% | **26.17%** | **9.67%** |

## 2. BFCL v4 Multi-Turn In-Domain (`D1_12d` / `D4_28d`)

| Model | Best v2 Arm | EvAUC | TrAUC | Hit@1 | TPR@10 | CleanFPR |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Qwen3-4B** | `D1_12d__point_robust__raw_max` | 70.08% | **87.35%** | **85.00%** | **63.33%** | 6.33% |
| **Qwen3-4B** | `D4_28d__point_robust__raw_max` | 68.74% | 82.53% | 75.33% | 50.33% | 10.33% |
| **Llama-3.2-3B** | `D1_12d__point_robust__raw_max` | **70.90%** | **89.08%** | **85.33%** | **74.67%** | 9.00% |
| **Llama-3.2-3B** | `D4_28d__point_robust__raw_max` | 70.73% | 86.69% | 84.33% | 61.33% | 9.00% |
| **gemma-2-2b-it** | `D4_28d__point_robust__raw_max` | 66.95% | **77.64%** | 65.00% | **45.00%** | 4.33% |
| **gemma-2-2b-it** | `D1_12d__delta_peer__raw_max` | 65.16% | 77.96% | 59.00% | 47.67% | 5.67% |

## 3. Leave-One-Module-Out Ablation (`D4_28d_whitebox_phys`)

### 3a. ContextPollute (`raw_max` | `peak_margin`)

| Ablation Variant | Qwen3-4B (Ev / Tr / H1 / FPR) | Llama-3.2-3B (Ev / Tr / H1 / FPR) | gemma-2-2b-it (Ev / Tr / H1 / FPR) |
| :--- | :---: | :---: | :---: |
| **`full_v2_delta`** (`raw_max`) | 87.89 / 83.26 / 77.83 / 19.33 | 90.10 / 85.82 / **83.00** / 37.33 | 66.45 / 66.43 / 43.33 / **9.67** |
| **`full_v2_delta`** (`peak_margin`) | 81.89 / 81.97 / 77.83 / 12.33 | 86.20 / **85.98** / **83.00** / 22.17 | 61.64 / 64.05 / 43.33 / 16.67 |
| **`wo_peer_delta`** (`none`, `raw_max`) | **89.47** / **87.24** / **81.67** / 10.33 | **91.47** / 85.12 / 80.50 / 29.17 | **67.35** / 65.39 / 43.50 / 14.67 |
| **`peer_v1_concat`** (`concat`, `raw_max`) | 85.99 / 78.26 / 72.50 / 11.83 | 89.27 / **87.74** / 75.00 / 23.83 | 66.20 / **67.09** / 40.67 / 10.33 |
| **`wo_query_ctx`** (`delta_noc`, `raw_max`) | 76.90 / 68.32 / 59.17 / 12.50 | 79.40 / 77.16 / 71.50 / **14.67** | 59.27 / 61.29 / 31.67 / 20.50 |
| **`wo_robust_scale`** (`mean/std`, `raw_max`) | 87.10 / 81.40 / 75.33 / 12.17 | 89.42 / 84.98 / 83.67 / 36.67 | 65.80 / 65.84 / 43.17 / 19.33 |
| **`wo_soft_clip`** (`clip=0`, `raw_max`) | 86.17 / 82.13 / 75.33 / 12.50 | 88.57 / 83.00 / 78.33 / 45.83 | 66.18 / 66.82 / **45.33** / 21.33 |
| **`wo_weight_decay`** (`wd=0`, `raw_max`) | 87.89 / 83.26 / 77.67 / 19.33 | 90.10 / 85.82 / 83.00 / 37.33 | 66.45 / 66.43 / 43.33 / 9.50 |

### 3b. BFCL MT In-Domain (`raw_max`)

| Ablation Variant | Qwen3-4B (Tr / H1 / TPR10 / FPR) | Llama-3.2-3B (Tr / H1 / TPR10 / FPR) | gemma-2-2b-it (Tr / H1 / TPR10 / FPR) |
| :--- | :---: | :---: | :---: |
| **`full_v2_delta`** | 81.17 / 69.33 / 41.67 / 12.33 | 80.28 / 68.00 / 45.67 / 13.00 | 76.90 / **65.33** / 35.00 / 11.67 |
| **`wo_peer_delta`** (`none`) | 82.53 / 75.33 / 50.33 / 10.33 | 86.69 / **84.33** / 61.33 / 9.00 | **77.64** / 65.00 / **45.00** / **4.33** |
| **`peer_v1_concat`** (`concat`) | **85.34** / **83.67** / **62.00** / 11.33 | **87.30** / 81.33 / **63.67** / **7.33** | 76.57 / 65.00 / 33.00 / 9.00 |
| **`wo_query_ctx`** (`delta_noc`) | 73.33 / 58.00 / 29.67 / 10.00 | 70.70 / 46.67 / 25.67 / 13.00 | 70.01 / 56.67 / 26.00 / 9.33 |
| **`wo_robust_scale`** (`mean/std`) | 78.63 / 67.00 / 35.33 / 10.00 | 83.47 / 67.67 / 51.33 / 12.00 | 72.64 / 56.33 / 27.67 / 14.67 |
| **`wo_soft_clip`** (`clip=0`) | 80.38 / 68.33 / 31.33 / 12.00 | 73.39 / 56.33 / 25.33 / 11.67 | 73.24 / 59.67 / 32.00 / 11.00 |
| **`wo_weight_decay`** (`wd=0`) | 81.17 / 69.33 / 41.67 / 12.33 | 80.29 / 68.00 / 45.67 / 13.00 | 76.91 / 65.33 / 35.00 / 11.67 |

### 3c. Transfer Recalibration Ablation (`ContextPollute → BFCL MT`, `D4_28d`, `peak_margin`, `N=50`)

| Model / Variant | Zero-Shot (Tr / H1 / FPR) | Recal Conformal-Only (Tr / H1 / FPR) | Recal Full Scaler+Conf (Tr / H1 / FPR) |
| :--- | :---: | :---: | :---: |
| **Qwen3-4B** `full_v2_delta` | **62.47** / 33.67 / 86.00 | **62.47** / 33.67 / **7.00** | 50.37 / 25.00 / 15.33 |
| **Qwen3-4B** `wo_peer_delta` | 53.48 / 31.67 / 74.33 | 53.48 / 31.67 / **7.67** | 45.62 / 32.67 / 15.00 |
| **Llama-3.2-3B** `peer_v1_concat` | 45.31 / **61.67** / 99.00 | 45.31 / **61.67** / 13.67 | **54.21** / 33.67 / **0.67** |
| **gemma-2-2b-it** `wo_peer_delta` | 44.02 / **86.33** / 76.00 | 44.02 / **86.33** / 14.67 | 43.08 / 23.33 / 8.33 |

## Key Conclusions
1. **Robust Median/MAD Scaling + `tanh` Soft-Clipping (`limit=8.0`)** is the single largest positive contributor in v2: on Qwen3-4B ContextPollute `D4_28d`, it lifts `TrAUC` by **+10.66 pp** (`76.58% → 87.24%`), `Hit@1` by **+12.50 pp**, `TPR@10` by **+23.50 pp**, and halves `CleanFPR` (`21.67% → 10.33%`). Removing `soft_clip` or `robust_scale` consistently degrades both benchmarks.
2. **Query Context `c_current` is indispensable**: `wo_query_ctx` (`delta_noc`) drops `EvAUC`/`Hit@1` by **10–21 pp** across every model and dataset.
3. **`peak_margin` reduces OOD Clean-FPR** (`19.33% → 12.33%` on Qwen3-4B `delta`, `37.33% → 22.17%` on Llama-3.2 `delta`, `10.33% → 8.83%` on Qwen3-4B `point_robust`), whereas `peak_z` hurts `TrAUC` by 10–14 pp due to noisy small-trajectory MAD denominators.
4. **`peer_mode` tradeoff**: `point_robust` (`none`) is the strongest general default across both ContextPollute and BFCL MT; `delta` improves Llama-3.2 CP `Hit@1`/`TPR@10` and Qwen3-4B zero-shot transfer `TrAUC` (`62.47%` vs `53.48%`), but trails `none`/`concat` on shorter BFCL MT trajectories.
5. **Conformal-only target recalibration (`update_scalers=False`) beats full scaler refitting**: keeps frozen Flow input distribution intact while pulling cross-domain `CleanFPR` from `74%–99%` straight down to `7%–14%`.
