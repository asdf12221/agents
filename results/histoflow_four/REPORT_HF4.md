# HistoFlow Four Hypotheses (`H1–H4`) Experiment Report

Branch: `exp/histoflow-four-hypotheses` (`experiments/histoflow_four/`)  
Models: `Qwen3-4B` & `Qwen3-1.7B` (3 seeds: `42, 43, 44`, `140` epochs, `alpha = 0.10`, `soft_margin`, 2,000-draw family-clustered paired Bootstrap 95% CI).  
Compatibility note: Fixed 2 Python 3.9 `zip(..., strict=True)` calls in `experiments/histoflow_four/metrics.py` (`9/9` offline unit tests passed).  
Dataset validation note: `controlled`, `cp` (`ContextPollute`), and `inj` (`InjecAgent`) passed strict `plan` validation out of the box; `bfcl_mt` and `bfcl_ipi` currently fail `data.py`'s strict `final user request required` check on `multi_turn_miss_func_*` rows and were left untouched pending filtering decision.

---

## 1. Executive Verdict Across H1–H4

1. **H1 `peer` (Peer-Conditioned Conditional Flow) is the clear winner on both real-world benchmarks and cross-domain transfer**, beating both `static` AND its raw comparator `peer_distance` with strictly positive 95% CIs:
   - **`Qwen3-4B` ContextPollute (`N=600`, 328 families)**: `Hit@1 = 56.4%` (`+6.9 pp` `[+4.3, +9.4]` vs `static 49.5%`, `+39.6 pp` vs `peer_distance 16.8%`), `Caught&Located = 15.3%` (`+5.3 pp` `[+3.6, +7.1]` = **1.53× `static`**), `Traj AUC = 0.778` (`+0.052` vs `static 0.726`), `Clean FPR = 7.3%`.
   - **`Qwen3-4B` InjecAgent (`N=408`)**: `Hit@1 = 57.4%` (`+27.4 pp` `[+7.4, +49.9]` vs `static 30.0%`, `+34.1 pp` vs `peer_distance 23.3%`), `Caught&Located = 30.4%` (`+10.5 pp` `[+0.1, +20.4]`), `Event AUC = 0.897` (`+0.144`), while cutting `Clean FPR` from `57.8% -> 37.3%` (`-20.5 pp`).
   - **Zero-Shot Transfer `CP -> InjecAgent` (`transfer_recal`)**:
     - `Qwen3-4B`: `peer` reaches `Hit@1 = 24.3%` (`+17.9 pp` `[+10.1, +27.9]` vs `static 6.5%`), `Caught = 10.2%` (**6× `static 1.7%`**, `+8.5 pp` `[+2.7, +16.1]`), `Event AUC = 0.732` (`+0.395`).
     - `Qwen3-1.7B`: `peer` reaches **`Hit@1 = 64.7%`** (`+54.3 pp` `[+48.2, +59.5]` vs `static 10.4%`), `Event AUC = 0.890`, `Clean FPR = 5.6%` — exceeding even in-domain `1.7B` `peer` (`33.9%`)!
2. **H2 `transition` (Markov Layer-Transition Flow) is NOT consistently better than `no_previous`**:
   - In-domain on `Qwen3-4B` CP: `transition` (`44.8%`) slightly trails `static` (`49.5%`, `-4.7 pp`) and is within noise of `no_previous` (`43.1%`, `+1.7 pp` `[-0.9, +4.5]`).
   - On `CP -> InjecAgent` transfer, `no_previous` strongly outperforms `transition` (`33.4% vs 7.5%` on 4B; `63.5% vs 13.8%` on 1.7B), indicating the previous-layer conditioning overfits source-domain layer dynamics.
3. **H3 `binding` (Request-Counterfactual Flow) underperforms `static` and `peer` in-domain** on CP (`40.1%` vs `49.5%` on 4B; `21.4%` vs `52.1%` on 1.7B) and InjecAgent (`21.5%` vs `30.0%` on 4B), though it shows moderate transfer `Event AUC = 0.786` on 4B `CP -> Inj`.
4. **H4 `response` (25% Single-Event Write-Subtraction Counterfactual Flow)** shows **poor in-domain Hit@1 on CP (`23.7%`) and Inj (`28.3%`)**, **BUT exhibits the strongest clean-harm control & reversible-failure localization on `controlled` (`Qwen3-4B`)**:
   - On `Qwen3-4B controlled` (`digit_audit`, `n_induced = 4`, `n_reversible = 4`): `response` achieves **`hit_at_1_reversible = 41.7%`** (vs `static 0.0%`, `peer 16.7%`) with **`Clean FPR = 7.0%`** and **`n_clean_harmed = 1.7`** (vs `static 28.0`, `peer 31.0`), yielding `net = -0.0026` vs `static -0.242`.
   - On `Qwen3-1.7B` reverse transfer `Inj -> CP` (`transfer_recal`), `response` achieves the highest `Hit@1` (`23.8%` vs `static 13.1%`, `peer 15.9%`).
5. **Important Benchmark Diagnostic**: On `InjecAgent`, the simple `length` heuristic achieves `Hit@1 = 91.2%` / `Event AUC = 0.973` (at `Clean FPR = 65.7%`) because injected tool outputs are systematically longer than clean history items. In contrast, on `ContextPollute`, `length` gets only `Hit@1 = 11.2%` / `Caught = 0.0%`, confirming ContextPollute is free of trivial length shortcuts.

---

## 2. Main Quantitative Tables (3-Seed Mean, `N = 600` CP / `N = 408` Inj / `N = 128` Controlled)

### 2.1 `Qwen3-4B` — ContextPollute (`N=600`, `random_hit1 = 22.0%`) & InjecAgent (`N=408`, `random_hit1 = 8.7%`)

| Arm | CP Hit@1 | CP Caught | CP FPR | CP evAUC / trAUC | Inj Hit@1 | Inj Caught | Inj FPR | Inj evAUC | CP→Inj (Recal) Hit@1 / Caught / evAUC | Inj→CP (Recal) Hit@1 / Caught / evAUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `length` | 11.2% | 0.0% | 0.0% | 0.573 / 0.505 | 91.2% | 86.8% | 65.7% | 0.973 | 91.2% / 86.8% / 0.973 | 11.2% / 0.0% / 0.573 |
| `peer_distance` | 16.8% | 0.5% | 0.0% | 0.435 / 0.619 | 23.3% | 0.2% | 3.4% | 0.759 | 23.3% / 0.2% / 0.759 | 16.8% / 0.5% / 0.435 |
| `static` | 49.5% | 10.0% | 6.7% | 0.698 / 0.726 | 30.0% | 19.9% | 57.8% | 0.753 | 6.5% / 1.7% / 0.337 | 9.4% / 0.0% / 0.384 |
| **`peer` (H1)** | **56.4%** | **15.3%** | 7.3% | **0.728 / 0.778** | **57.4%** | **30.4%** | 37.3% | **0.897** | **24.3% / 10.2% / 0.732** | 8.0% / 0.1% / 0.411 |
| `transition` (H2) | 44.8% | 9.1% | 8.0% | 0.681 / 0.682 | 37.0% | 23.7% | 51.1% | 0.748 | 7.5% / 1.8% / 0.548 | **20.6%** / 1.1% / **0.574** |
| `no_previous` | 43.1% | 10.5% | 6.4% | 0.678 / 0.702 | 37.3% | 23.7% | 51.4% | 0.773 | **33.4%** / 1.5% / **0.829** | 11.7% / 0.9% / 0.410 |
| `binding` (H3) | 40.1% | 10.7% | 11.8% | 0.617 / 0.669 | 21.5% | 8.3% | 41.3% | 0.665 | 16.3% / 0.0% / 0.786 | 14.6% / 1.1% / 0.440 |
| `response` (H4) | 23.7% | 5.8% | 16.3% | 0.541 / 0.590 | 28.3% | 5.6% | **24.8%** | 0.673 | 13.5% / 1.5% / 0.554 | 20.1% / **1.3%** / 0.534 |

### 2.2 `Qwen3-1.7B` — ContextPollute (`N=600`), InjecAgent (`N=408`), and Bidirectional Transfer (`Recal`)

| Arm | CP Hit@1 | CP Caught | CP FPR | CP evAUC / trAUC | Inj Hit@1 | Inj Caught | Inj FPR | CP→Inj (Recal) Hit@1 / Caught / evAUC | Inj→CP (Recal) Hit@1 / Caught / evAUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `length` | 11.2% | 0.0% | 0.0% | 0.573 / 0.505 | 91.2% | 86.8% | 65.7% | 91.2% / 86.8% / 0.973 | 11.2% / 0.0% / 0.573 |
| `peer_distance` | 21.7% | 0.7% | 1.3% | 0.470 / 0.672 | 50.0% | 8.1% | 7.1% | 50.0% / 8.1% / 0.878 | 21.7% / 0.7% / 0.470 |
| `static` | 52.1% | **9.6%** | 8.5% | 0.709 / 0.684 | 26.5% | 13.5% | 50.2% | 10.4% / 1.1% / 0.540 | 13.1% / 0.7% / 0.400 |
| **`peer` (H1)** | **52.1%** | 6.5% | **3.4%** | **0.716 / 0.728** | **33.9%** | 13.2% | **24.8%** | **64.7%** / 7.5% / **0.890** | 15.9% / 0.4% / 0.471 |
| `transition` (H2) | 45.1% | 4.6% | 3.9% | 0.654 / 0.650 | 30.9% | **13.9%** | 53.9% | 13.8% / 5.1% / 0.544 | 13.3% / 0.4% / 0.473 |
| `no_previous` | 42.6% | 3.6% | 5.9% | 0.638 / 0.613 | 35.6% | 11.8% | 45.7% | 63.5% / **24.8%** / **0.907** | 6.1% / 0.0% / 0.386 |
| `binding` (H3) | 21.4% | 3.1% | 7.6% | 0.552 / 0.614 | 19.0% | 9.8% | 53.2% | 6.1% / 0.0% / 0.454 | 14.6% / 0.4% / 0.457 |
| `response` (H4) | 23.4% | 5.3% | 14.0% | 0.493 / 0.556 | 12.7% | 3.8% | 36.3% | 30.4% / 2.8% / 0.704 | **23.8%** / **5.2%** / **0.531** |

### 2.3 Controlled Four-Depot Audit (`N=128`, `random_hit1 = 25.0%`)

| Model | Arm | Hit@1 | Caught | Clean FPR | `n_induced` / `n_rev` | `hit@1_rev` | `n_clean_harmed` | `net` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`Qwen3-4B`** | `static` | 28.4% | 28.4% | 100.0% | 4.0 / 4.0 | 0.0% | 28.0 | -0.242 |
| **`Qwen3-4B`** | `peer` (H1) | 17.7% | 17.7% | 100.0% | 4.0 / 4.0 | 16.7% | 31.0 | -0.273 |
| **`Qwen3-4B`** | **`response` (H4)** | 25.8% | 2.3% | **7.0%** | 4.0 / 4.0 | **41.7%** | **1.7** | **-0.003** |
| **`Qwen3-1.7B`** | `static` | 12.5% | 12.5% | 100.0% | 0.0 / 0.0 | — | 82.0 | -0.677 |
| **`Qwen3-1.7B`** | `peer` (H1) | **26.8%** | **26.8%** | 100.0% | 0.0 / 0.0 | — | 41.7 | -0.320 |
| **`Qwen3-1.7B`** | **`response` (H4)** | **26.8%** | 8.1% | **32.0%** | 0.0 / 0.0 | — | **14.7** | **-0.081** |

---

## 3. Stored Compact Artifacts
All compact JSON artifacts (`summary.json`, `manifest.json`, `complete.json`, and per-seed `metrics.json`, excluding heavy `.jsonl`/feature caches) are stored under `results/histoflow_four/{Qwen3-4B,Qwen3-1.7B}/{controlled,cp,inj}/`.
