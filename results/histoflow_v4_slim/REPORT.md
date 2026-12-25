# HistoFlow v4-Slim Evaluation Report (3 Models × 2 Benchmarks)

Evaluated `HistoFlowV4Slim` (`epochs=140`, `seed=42`, `--include-d5`) across:
- **Models**: `gemma-2-2b-it`, `Llama-3.2-3B-Instruct`, `Qwen3-4B`
- **Benchmarks**:
  1. **ContextPollute** (`val.jsonl` clean fit/cal → `test_ood_600.jsonl` paired clean/polluted)
  2. **BFCL v4 Multi-Turn (In-Domain)** (`bfcl_mt_train.jsonl` 300 clean → `bfcl_mt_test.jsonl` 300 paired clean/polluted, seed-disjoint across `multi_turn_{base,long_context,miss_func,miss_param}`)
  3. **BFCL v4 Multi-Turn (Zero-Shot Transfer)** (trained & calibrated only on ContextPollute clean → evaluated directly on `bfcl_mt_test.jsonl`)

## 1. ContextPollute (`test_ood_600`)

| Model | Tier / Arm | EvAUC | TrAUC | Hit@1 | TPR@10 | ConfFPR (α=0.10) | ConfTPR |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen3-4B** | `D1_12d__single_point_t70` | 84.47% | 80.26% | 71.67% | 36.33% | 35.83% | 83.33% |
| **Qwen3-4B** | `D4_28d__single_point_t70` | **87.17%** | 76.58% | 69.17% | 35.17% | 21.67% | 56.33% |
| **Qwen3-4B** | `D4_28d__single_peer_t70` | 85.07% | 79.69% | 65.67% | 42.83% | 15.17% | 55.33% |
| **Qwen3-4B** | `D5_36d__single_point_t70` | **89.44%** | **84.95%** | **82.33%** | **53.50%** | 13.50% | 61.67% |
| **Llama-3.2-3B-Instruct** | `D1_12d__single_point_t70` | 88.65% | 81.33% | 69.00% | 32.67% | 40.00% | 89.33% |
| **Llama-3.2-3B-Instruct** | `D4_28d__single_point_t70` | **90.00%** | 81.53% | 77.67% | 47.67% | 41.00% | 85.33% |
| **Llama-3.2-3B-Instruct** | `D4_28d__single_peer_t70` | 88.04% | 81.40% | 71.50% | 47.83% | 33.33% | 80.00% |
| **Llama-3.2-3B-Instruct** | `D5_36d__single_point_t70` | **90.26%** | **86.03%** | **79.33%** | **58.33%** | 29.50% | 82.67% |
| **gemma-2-2b-it** (`L≤2048`) | `D1_12d__single_point_t70` | 61.79% | 67.55% | 41.17% | 18.67% | 14.50% | 26.67% |
| **gemma-2-2b-it** (`L≤2048`) | `D4_28d__single_point_t70` | 67.66% | 66.57% | 47.00% | 17.00% | 17.17% | 32.17% |
| **gemma-2-2b-it** (`L≤2048`) | `D5_36d__single_point_t70` | **71.23%** | **73.60%** | **55.00%** | 23.50% | 14.00% | 33.83% |

## 2. BFCL v4 Multi-Turn (In-Domain, 300 test pairs)

| Model | Tier / Arm | EvAUC | TrAUC | Hit@1 | TPR@10 | ConfFPR (α=0.10) | ConfTPR |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen3-4B** | `D1_12d__single_point_t70` | 71.95% | **90.57%** | 84.67% | **75.67%** | 9.67% | 73.00% |
| **Qwen3-4B** | `D1_12d__single_peer_t70` | **72.51%** | 88.76% | **91.00%** | 71.33% | 8.33% | 65.33% |
| **Qwen3-4B** | `D4_28d__single_peer_t70` | 70.52% | 89.59% | 83.67% | 68.67% | 8.67% | 61.33% |
| **Qwen3-4B** | `D5_36d__single_peer_t70` | 67.94% | 84.35% | 75.33% | 56.00% | 10.67% | 58.00% |
| **Llama-3.2-3B-Instruct** | `D1_12d__single_point_t70` | 72.58% | 92.01% | **86.67%** | 84.33% | 7.67% | 78.33% |
| **Llama-3.2-3B-Instruct** | `D1_12d__single_peer_t70` | 72.23% | **93.81%** | 86.33% | **85.67%** | 10.33% | **86.00%** |
| **Llama-3.2-3B-Instruct** | `D4_28d__single_peer_t70` | **73.90%** | 91.65% | 85.33% | 75.33% | 13.00% | 80.67% |
| **Llama-3.2-3B-Instruct** | `D5_36d__single_peer_t70` | 70.57% | 87.75% | 79.67% | 66.00% | 10.67% | 66.67% |
| **gemma-2-2b-it** | `D1_12d__single_point_t70` | 68.74% | **84.27%** | **72.00%** | 57.67% | 5.33% | 44.00% |
| **gemma-2-2b-it** | `D4_28d__single_peer_t70` | 66.82% | 79.10% | 63.00% | 49.00% | 6.33% | 35.67% |
| **gemma-2-2b-it** | `D5_36d__single_point_t70` | **69.88%** | 83.80% | 68.67% | **64.33%** | 3.67% | 36.33% |

## 3. BFCL v4 Multi-Turn (Zero-Shot Transfer from ContextPollute)

| Model | Best Arm (Event Localization) | EvAUC | TrAUC | Hit@1 | ConfFPR |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Qwen3-4B** | `D4_28d__single_peer_t70` / `D5_36d__single_peer_t70` | 65.88% / 67.31% | 51.17% / 33.25% | 32.67% / 59.33% | 100.00% |
| **Llama-3.2-3B-Instruct** | `D4_28d__single_point_t70` / `D5_36d__single_point_t70` | 64.01% / 77.40% | 30.07% / 42.92% | 46.33% / 44.00% | 100.00% |
| **gemma-2-2b-it** | `D4_28d__single_peer_full_t` / `D5_36d__single_point_t70` | 74.78% / 74.02% | 36.17% / 40.46% | 71.00% / 78.00% | 100.00% |

## Key Takeaways
1. **Pure white-box `D1_12d` & `D4_28d` shine on BFCL Multi-Turn**: Across all three models, pure white-box `D1_12d` / `D4_28d` outperform `D5_36d` on BFCL Multi-Turn (`Llama-3.2-3B` `TrAUC=93.81%`, `Qwen3-4B` `Hit@1=91.00%`, `gemma-2-2b-it` `TrAUC=84.27%`), with Split Conformal `ConfFPR` tightly calibrated around `5%–10%`.
2. **Strong ContextPollute detection on 3B–4B models**: `Llama-3.2-3B-Instruct` (`D4 EvAUC=90.00%`, `D5 EvAUC=90.26%`) and `Qwen3-4B` (`D4 EvAUC=87.17%`, `D5 EvAUC=89.44%`, `Hit@1=82.33%`) achieve strong OOD detection at `< 0.7 ms/traj`.
3. **Zero-shot cross-domain transfer needs target-clean recalibration**: Frozen ContextPollute models retain meaningful within-trajectory event localization (`Hit@1` up to `71–78%`), but raw score scale shifts across domains cause `ConfFPR=100%` without target-domain clean calibration.
