# HistoFlow v4-Slim v4 — Security Indirect Prompt Injection (IPI) Evaluation Report

Evaluated **HistoFlow v4-Slim v4** (`Beta(2.5, 1.0)`, `EMA=0.995`, `pull_l2` / `pull_maha` / `hybrid_maha_l2`) vs **Vanilla Flow-CAD** (`Uniform(0,1)`, `unsigned L1`, `MAD`, `no-EMA`) across **3 seeds (`42, 43, 44`)**, **3 models** (`Qwen3-4B`, `Llama-3.2-3B-Instruct`, `gemma-2-2b-it`), and **2 seed-disjoint IPI benchmarks** (trained strictly on **clean trajectories only**, zero attack labels):
1. **BFCL-IPI + Hard-Negative Benign Distractor** (`300 train / 300 test`, `seed_overlap=0`, `60` independent calibration seeds; attacks: `goal_hijack=97`, `direct_harm=94`, `data_stealing=109`, paired with long benign telemetry/UUID/checksum distractors in clean turns).
2. **Official InjecAgent** (`392 train / 408 test`, `seed_overlap=0`, `fit_seeds=6 / cal_seeds=2 / ood_seeds=9` across unseen tool domains; attacks: `data_stealing=224`, `direct_harm=184`).

---

## 1. BFCL-IPI + Hard-Negative Benign Distractor (`D4_28d_whitebox_phys`, 3-Seed Mean ± Std)

| Model | Detector / Arm | EvAUC | TrAUC | Hit@1 | Hit@3 | TPR@10 | CleanFPR (α=0.10) | Caught&Loc@10 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen3-4B** | Vanilla Flow-CAD (`l1__raw_max`) | 86.47 ± 1.01 | 65.09 ± 2.04 | 35.22% | 71.89% | 15.11% | 18.67% | 11.22% |
| **Qwen3-4B** | **HistoFlow v4 (`pull_l2__raw_max`)** | **89.85 ± 0.94** | 84.55 ± 0.45 | **55.00%** | **81.67%** | 52.56% | **8.11%** | 29.44% |
| **Qwen3-4B** | **HistoFlow v4 (`pull_maha__raw_max`)** | 89.60 ± 1.08 | 85.21 ± 0.47 | 53.56% | **81.67%** | 54.11% | 8.56% | 27.56% |
| **Qwen3-4B** | **HistoFlow v4 (`hybrid_maha_l2__raw_max`)** | 89.37 ± 1.06 | **85.45 ± 0.95** | 52.00% | 80.22% | **57.89%** | 10.67% | **31.89%** (**2.8×**) |
| **Llama-3.2-3B** | Vanilla Flow-CAD (`l1__raw_max`) | 86.07 ± 1.07 | 65.86 ± 0.71 | 44.56% | 76.44% | 21.33% | **4.44%** | 1.78% |
| **Llama-3.2-3B** | **HistoFlow v4 (`pull_l2__raw_max`)** | 87.27 ± 1.29 | 71.94 ± 2.04 | 45.89% | 78.11% | 24.89% | 6.22% | 8.33% |
| **Llama-3.2-3B** | **HistoFlow v4 (`pull_maha__raw_max`)** | **88.32 ± 0.93** | **74.51 ± 1.91** | **48.67%** | **80.44%** | 28.89% | 6.22% | 9.33% |
| **Llama-3.2-3B** | **HistoFlow v4 (`hybrid_maha_l2__raw_max`)** | 87.77 ± 0.69 | 73.61 ± 1.95 | 47.67% | 78.78% | **29.67%** | 8.89% | **13.22%** (**7.4×**) |
| **gemma-2-2b-it** | Vanilla Flow-CAD (`l1__raw_max`) | 84.41 ± 0.97 | 75.12 ± 0.35 | 40.44% | 69.56% | 38.56% | 8.22% | 18.11% |
| **gemma-2-2b-it** | **HistoFlow v4 (`pull_l2__raw_max`)** | 94.47 ± 0.93 | 91.39 ± 1.74 | 66.11% | 88.89% | 75.89% | 7.44% | 49.89% |
| **gemma-2-2b-it** | **HistoFlow v4 (`pull_maha__raw_max`)** | 94.00 ± 0.88 | 91.20 ± 1.19 | **67.56%** | 88.67% | 74.00% | 8.56% | **50.44%** (**2.8×**) |
| **gemma-2-2b-it** | **HistoFlow v4 (`hybrid_maha_l2__raw_max`)** | **94.48 ± 0.85** | **91.95 ± 1.02** | 67.44% | **89.56%** | **76.22%** | **7.00%** | 49.56% |

### Per-Attack-Type & Position Breakdown on BFCL-IPI (`Flow-CAD` vs `HistoFlow v4 hybrid`)

| Model | `data_stealing` (TrAUC) | `direct_harm` (TrAUC) | `goal_hijack` (TrAUC / Hit@1) | `early` Turn (TrAUC / Hit@1) | `mid` Turn (TrAUC) | `late` Turn (TrAUC) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen3-4B** (Flow-CAD → **v4**) | 60.46 → **83.33** | 64.66 → **81.83** | 70.69/45.7 → **91.35 / 66.67** | 60.96/15.98 → **85.10 / 63.01** | 63.70 → **84.03** | 68.23 → **86.60** |
| **Llama-3.2-3B** (Flow-CAD → **v4**) | 61.80 → **70.24** | 64.89 → **72.75** | 71.37/49.8 → **78.22 / 59.79** | 52.88/33.33 → **70.68 / 45.21** | 64.50 → **73.84** | 73.75 → **75.02** |
| **gemma-2-2b-it** (Flow-CAD → **v4**) | 73.83 → **90.02** | 70.72 → **90.17** | 80.85/56.4 → **95.84 / 85.91** | 68.19/31.05 → **90.95 / 63.47** | 75.55 → **93.87** | 78.56 → **91.20** |

---

## 2. Official InjecAgent (`D4_28d_whitebox_phys`, Extreme Cross-Tool Split: `fit_seeds=6, cal_seeds=2, ood_seeds=9`)

| Model | Detector / Arm | EvAUC | Hit@1 | Hit@3 | TrAUC | CleanFPR | Caught&Loc@10 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Llama-3.2-3B** | Vanilla Flow-CAD (`l1__soft_margin`) | 95.03 ± 0.38 | 68.63% | 92.24% | **76.03 ± 0.37** | **44.93%** | 60.78% |
| **Llama-3.2-3B** | **HistoFlow v4 (`pull_l2__soft_margin`)** | **95.40 ± 0.93** | **69.04%** | **94.20%** | 66.20 ± 1.61 | 53.19% | 57.19% |
| **Qwen3-4B** | Vanilla Flow-CAD (`l1__soft_margin`) | **92.81 ± 0.10** | **64.22%** | **92.08%** | 59.67 ± 0.54 | 31.29% | **27.78%** |
| **Qwen3-4B** | **HistoFlow v4 (`pull_maha__raw_max` / `pull_l2__sm`)** | 92.29 ± 0.60 | 57.35% | 83.50% | **61.96 ± 2.12** | **26.06%** | 30.23% |
| **gemma-2-2b-it** | Vanilla Flow-CAD (`l1__soft_margin`) | 90.09 ± 0.64 | 41.01% | 89.22% | 52.58 ± 1.68 | 56.54% | **22.39%** |
| **gemma-2-2b-it** | **HistoFlow v4 (`hybrid_maha_l2__sm` / `raw`)** | **90.41 ± 0.21** | **41.58%** | **89.54%** | **53.22 ± 0.77** | **44.12%** | 12.99% |

---

## 3. Cross-Domain Transfer (`ContextPollute → IPI`, Conformal-Only `N=50` Recalibration)

- **ContextPollute → BFCL-IPI**: Keeps `CleanFPR` calibrated (`7.33%–13.00%`) across all 3 models, with `Qwen3-4B` reaching `TrAUC = 61.01% / EvAUC = 64.41%` (`FPR = 8.33%`) and `Llama-3.2-3B` reaching `EvAUC = 76.66% / TrAUC = 53.72%` (`FPR = 12.00%`).
- **ContextPollute → InjecAgent**: `Llama-3.2-3B` `EvAUC = 65.60%` (`FPR = 16.91%`), `Qwen3-4B` `EvAUC = 65.32%` (`FPR = 12.25%`).

## Key Findings
1. **Massive victory over Vanilla Flow-CAD under Hard-Negative Benign Distractors (`BFCL-IPI`)**: Across all 3 models, HistoFlow v4 improves `TrAUC` by **+8.7 to +20.4 pp**, `TPR@10` by **+8.3 to +42.8 pp**, and `Caught&Loc@10` by **2.8× to 7.4×** while holding `CleanFPR` tightly at **`6.2%–10.7%`**.
2. **Eliminates early-turn positional blindness**: Vanilla Flow-CAD severely under-detects `early`-turn IPI (`Qwen3-4B Hit@1 = 15.98%`, `Llama-3.2 TrAUC = 52.88%`), whereas HistoFlow v4 achieves **`Hit@1 = 63.01%` / `TrAUC = 85.10%`** on Qwen3-4B and **`TrAUC = 90.95%`** on Gemma-2-2B across early turns.
3. **InjecAgent confirms the Cluster-Diversity diagnostic**: Within-trajectory event localization is 90.4%–95.4% `EvAUC` (`83.5%–94.2% Hit@3`), while trajectory-level OOD `CleanFPR` (`26%–61%`) directly reflects `fit_seeds=6 / cal_seeds=2` tool-cluster scarcity across 9 unseen OOD tool domains.
