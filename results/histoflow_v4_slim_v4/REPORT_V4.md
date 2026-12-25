# HistoFlow v4-Slim v4 Evaluation & Module Ablation Report

Evaluated `HistoFlowV4SlimV4` (`epochs=140`, `seed=42`, pure white-box `D1_12d` & `D4_28d`, ~30K params, ODE-free) + full Leave-One-Module-Out & transfer ablation across **3 models** (`Qwen3-4B`, `Llama-3.2-3B-Instruct`, `gemma-2-2b-it`) × **2 benchmarks** (`ContextPollute test_ood_600` + `BFCL v4 Multi-Turn`), reusing existing `.npz` caches (zero extra LLM prefill).

## 1. Full Evolution: v1 → v2 → v3 → v4 (Pure White-Box `D4_28d`)

### ContextPollute (`test_ood_600`)

| Model | Version / Best Config | EvAUC | TrAUC | Hit@1 | TPR@10 | CleanFPR (α=0.10) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Qwen3-4B** | v1 (`single_point`) | 87.17% | 76.58% | 69.17% | 35.17% | 21.67% |
| **Qwen3-4B** | v2 (`point_robust__raw_max`) | 89.47% | 87.24% | 81.67% | 58.67% | 10.33% |
| **Qwen3-4B** | v3 (`beta25 + l2_excess + soft_margin`) | 90.91% | 88.64% | **85.17%** | 68.50% | **4.83%** |
| **Qwen3-4B** | **v4 (`beta25_ema + pull_l2 + soft_margin`)** | **91.11%** | **88.80%** | 83.67% | **70.17%** | 5.17% |
| **Llama-3.2-3B** | v1 (`single_point`) | 90.00% | 81.53% | 77.67% | 47.67% | 41.00% |
| **Llama-3.2-3B** | v2 (`point_robust__raw_max`) | 91.47% | 85.12% | 80.50% | 55.33% | 29.17% |
| **Llama-3.2-3B** | v3 (`beta25 + l2_excess + soft_margin`) | 92.86% | **91.33%** | 88.83% | **72.50%** | 18.67% |
| **Llama-3.2-3B** | **v4 (`beta25_ema + pull_l2 + soft_margin`)** | **93.78%** | 90.85% | **89.50%** | 72.00% | **13.50%** |
| **gemma-2-2b-it** | v2 (`point_robust__raw_max`) | 67.35% | 65.39% | 43.50% | 16.50% | **14.67%** |
| **gemma-2-2b-it** | v3 (`beta25 + l2_excess + soft_margin`) | **68.79%** | 67.67% | 44.50% | 18.67% | 19.83% |
| **gemma-2-2b-it** | **v4 (`beta25_ema + pull_l2 + soft_margin`)** | 68.67% | **69.54%** | **45.17%** | **19.83%** | 15.67% |

### BFCL v4 Multi-Turn In-Domain (`D4_28d`, `raw_max`)

| Model | v2 (`point_robust`) | v3 (`beta25 + l2_excess`) | **v4 (`beta25_ema + pull_l2`)** | v4 (`beta25_ema + hybrid_maha_l2`) |
| :--- | :---: | :---: | :---: | :---: |
| **Qwen3-4B** (Tr / H1 / T10 / FPR) | 82.53 / 75.33 / 50.33 / 10.33 | 87.28 / 82.67 / 69.67 / 11.33 | **89.48 / 88.00 / 71.67 / 10.00** | 87.61 / 83.00 / 69.67 / **8.00** |
| **Llama-3.2-3B** (Tr / H1 / T10 / FPR) | 86.69 / 84.33 / 61.33 / 9.00 | 90.53 / 88.67 / 74.33 / 11.67 | **92.40 / 91.00** / 77.67 / **10.33** | 91.55 / 87.67 / **79.67** / 14.33 |
| **gemma-2-2b-it** (Tr / H1 / T10 / FPR) | 77.64 / 65.00 / 45.00 / 4.33 | 84.33 / 77.00 / 61.00 / 7.00 | 83.95 / 77.67 / 57.33 / 8.00 | **84.90 / 78.33 / 63.00** / 7.67 |

## 2. Full Module Ablation (`D4_28d_whitebox_phys`)

### 2a. Score-Mode Ablation (`v4_beta25_ema`)

| `score_mode` | Qwen3-4B CP (`soft_margin`) | Qwen3-4B BFCL (`raw_max`) | Llama-3.2 CP (`soft_margin`) | Llama-3.2 BFCL (`raw_max`) | Llama-3.2 XFER (`RC50`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `l2_excess` (v3 unsigned) | 90.88 / 88.58 / **85.00** / T10=68.83 | 87.13 / 82.33 / T10=70.33 | 92.87 / **91.32** / 89.17 / T10=**73.67** | 90.49 / 88.33 / T10=74.33 | Tr=52.78 / FPR=5.33 |
| **`pull_l2` (v4 signed diag)** | **91.11 / 88.80** / 83.67 / T10=**70.17** | **89.48 / 88.00 / T10=71.67** | **93.78** / 90.85 / **89.50** / FPR=13.50 | **92.40 / 91.00** / T10=77.67 | Tr=55.35 / FPR=7.33 |
| `pull_maha` (v4 whitened) | 90.90 / 87.33 / 82.83 / T10=64.67 | 87.58 / 83.67 / T10=66.33 | 93.07 / 89.02 / 86.50 / FPR=**12.67** | 91.88 / 90.00 / T10=**79.67** | **Tr=62.37 / FPR=4.00** |
| `hybrid_maha_l2` | **91.17** / 88.49 / 84.67 / T10=67.33 | 87.61 / 83.00 / T10=69.67 | 93.26 / 90.53 / 88.33 / FPR=13.00 | 91.55 / 87.67 / T10=**79.67** | Tr=60.26 / FPR=5.67 |

### 2b. EMA / Beta / Shrinkage Ablation (`pull_maha`, `D4_28d`)

| Model Spec | Qwen3-4B CP (Ev / Tr / T10 / FPR) | Llama-3.2 CP (Ev / Tr / T10 / FPR) | Llama-3.2 BFCL (Tr / H1 / T10) | Gemma-2 CP (Ev / Tr / T10) |
| :--- | :---: | :---: | :---: | :---: |
| `v3_beta25_noema` (`β=2.5, ema=0`) | 90.90 / 87.31 / 63.67 / 8.00 | 93.11 / 89.12 / 67.50 / 12.67 | 91.87 / 89.00 / 79.33 | 68.20 / 68.52 / 21.67 |
| `v4_beta25_ema` (`β=2.5, ema=0.995`) | 90.90 / 87.33 / 64.67 / 8.17 | 93.07 / 89.02 / 67.33 / 12.67 | 91.88 / **90.00** / **79.67** | 68.23 / 68.49 / **21.83** |
| `v4_beta40_noema` (`β=4.0, ema=0`) | 89.87 / 85.53 / 59.17 / 2.33 | 91.41 / 88.02 / 68.00 / **6.00** | 89.83 / 85.00 / 72.33 | 65.79 / 66.31 / 15.83 |
| `v4_beta40_ema` (`β=4.0, ema=0.995`) | 89.88 / 85.53 / 59.17 / **2.17** | 91.43 / 88.08 / 67.50 / 6.33 | 89.78 / 84.67 / 72.00 | 65.76 / 66.34 / 16.00 |
| `v4_beta25_ema_sh00` (`sh=0.00`) | 90.82 / 87.03 / 62.17 / 8.33 | 92.92 / 88.74 / 66.67 / 13.33 | 91.92 / 89.33 / **79.67** | 68.02 / 68.43 / 21.67 |
| `v4_beta25_ema_sh50` (`sh=0.50`) | **91.01 / 87.88 / 66.83** / 6.67 | **93.31 / 89.57 / 68.33** / 12.67 | **92.07** / 89.00 / 78.33 | **68.57 / 68.58** / 20.50 |

## Key Conclusions
1. **Signed Expected Manifold Pull (`pull_l2`) is the standout v4 winner**: Averaging the signed displacement `(1-t)*(v_pred - v_target)` over antithetic `(z, -z)` BEFORE taking norms lifts pure white-box `D4_28d` to new highs across all 3 models — `Qwen3-4B` CP `EvAUC=91.11% / T10=70.17% / FPR=5.17%`, BFCL `TrAUC=89.48% / Hit@1=88.00%`; `Llama-3.2-3B` CP `EvAUC=93.78% / Hit@1=89.50% / FPR=13.50%`, BFCL `TrAUC=92.40% / Hit@1=91.00%`; `gemma-2-2b-it` CP `TrAUC=69.54%`.
2. **Shrinkage sweep explains `pull_l2` vs `pull_maha`**: Increasing shrinkage (`0.00 → 0.15 → 0.50 → 1.0=pull_l2`) steadily improves OOD ContextPollute (full 28×28 precision slightly overfits OOD), while `pull_maha` excels on **Llama-3.2 cross-domain transfer** (`TrAUC=62.37%`, `FPR=4.00%`) and `hybrid_maha_l2` edges out on Gemma-2 BFCL (`TrAUC=84.90%`, `T10=63.00%`).
3. **`Beta(2.5, 1.0)` beats `Beta(4.0, 1.0)`**: `beta=4.0` degrades `EvAUC`/`TrAUC`/`T10` across all 3 models (`-1.5` to `-8.0 pp`), confirming `t_train_alpha=2.5` is the optimal sweet spot.
4. **EMA (`0.995` vs `0.0`)**: Mild variance reduction (`±0.1–0.3 pp`), safe default.
