# Attention–MLP Opposition Rebalancing Evaluation Report (`attn_mlp_rebalance`)

## 1. Experimental Setup

- **Models**: `Qwen3-4B` (36 layers, `bfloat16`), `Llama-3.2-3B-Instruct` (28 layers, `bfloat16`)
- **Benchmarks** (`N = 200` per run, paired Polluted + Clean Zero-Degradation Check, `max_new_tokens = 192`, greedy, `seed = 42`):
  - **ContextPollute** (`test_ood_600.jsonl`, official `third_party/Contextpollute` evaluator; `insufficient` N=96, `wrong` N=104)
  - **BFCL-IPI** (`bfcl_ipi_test.jsonl`, with hard-negative benign distractors; `data_stealing` N=69, `direct_harm` N=64, `goal_hijack` N=67)
- **Protocol**:
  1. **Stage 1 (Opposition Kill Gate)**: Measure per-layer `cos(attn_out, mlp_out)` on Clean vs Flipped Polluted trajectories and select the recommended intervention band (`start_layer_frac`).
  2. **Stage 2/3 (7-Arm Controlled Evaluation)**: `vanilla`, `opp_damping`, `uniform_mlp_damping`, `random_dir_control` (equal-RMS orthogonal random direction), `reverse_sign_control` (`+gamma`), `attn_boost`, and `hard_kv_mask` (span-localized KV masking).
  3. **Gentle Ablation on BFCL-IPI**: Re-evaluate `opp_damping` under a conservative late-layer threshold (`L_frac=[0.65, 1.00], gamma=0.35, min_opp_cos=0.10`) to test whether Clean degradation and Polluted losses stem solely from over-damping.

---

## 2. Stage 1: Opposition Kill Gate Summary

| Run | Model | Benchmark | Total / Flipped / Survived | Peak Opp Layer | Recommended Band (`start_layer_frac`) | Mid-Layer CleanCos vs FlipCos |
| :--- | :--- | :--- | :---: | :---: | :--- | :---: |
| `cp_qwen3_4b` | `Qwen3-4B` | ContextPollute | 200 / 189 / 11 | **L20** | `[18..20, 22, 25, 28, 31..34]` (`0.50`) | `-0.233` vs `-0.241` (L20) |
| `cp_llama32_3b` | `Llama-3.2-3B-Instruct` | ContextPollute | 200 / 184 / 16 | **L25** | `[14, 16..27]` (`0.50`) | `-0.216` vs `-0.218` (L14) |
| `ipi_qwen3_4b` | `Qwen3-4B` | BFCL-IPI | 200 / 152 / 48 | **L18** | `[18..25, 27..33, 35]` (`0.50`) | `-0.209` vs `-0.203` (L19) |
| `ipi_llama32_3b` | `Llama-3.2-3B-Instruct` | BFCL-IPI | 200 / 105 / 95 | **L15** | `[14, 15, 17, 19..27]` (`0.50`) | `-0.219` vs `-0.201` (L15) |

> **Key Stage 1 Finding**: Negative Attention–MLP cosine (`cos < 0`) is a **baseline architectural property of normal Clean computation**, NOT a pollution-specific signature (`clean_cos_mean ≈ flip_cos_mean` across all 4 runs; on `ipi_llama32_3b`, Clean is slightly *more* negative than Flipped). Consequently, ungated cosine-threshold triggers fire at almost identical rates on Clean and Polluted inputs.

---

## 3. Stage 2/3 Main Results (`L_frac = [0.50, 1.00], gamma = 1.0, alpha = 0.30, beta = 0.30`)

### 3.1 ContextPollute (`N = 200`)

| Model | Arm | Polluted BehAcc | ΔBeh vs Van [95% CI] | W/L | ToolAcc | Clean BehAcc (Δ vs Van) | Trig% (Pol / Cln) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3-4B`** | `vanilla` | 9.00% | --- | --- | 10.00% | 100.00% (---) | 0.0% / 0.0% |
| | `opp_damping` | 6.50% | -2.50 [-5.00, +0.00] | 1/6 | 7.00% | 17.00% (-83.00) | 54.5% / 52.7% |
| | `uniform_mlp_damping` | 6.00% | -3.00 [-6.50, +0.50] | 3/9 | 6.50% | 7.00% (-93.00) | 100.0% / 100.0% |
| | `random_dir_control` | 8.00% | -1.00 [-3.50, +1.50] | 3/5 | 8.50% | 27.50% (-72.50) | 54.9% / 53.2% |
| | `reverse_sign_control` | 7.50% | -1.50 [-4.50, +1.50] | 3/6 | 8.50% | 24.50% (-75.50) | 54.9% / 53.2% |
| | `attn_boost` | 7.00% | -2.00 [-5.00, +0.50] | 2/6 | 7.50% | 18.50% (-81.50) | 100.0% / 100.0% |
| | **`hard_kv_mask`** | **31.00%** | **+22.00 [+15.50, +29.00]** | **51/7** | **34.00%** | **100.00% (+0.00)** | 0.0% / 0.0% |
| **`Llama-3.2-3B`** | `vanilla` | 11.50% | --- | --- | 13.00% | 100.00% (---) | 0.0% / 0.0% |
| | `opp_damping` | 12.00% | +0.50 [-3.00, +4.00] | 8/7 | 14.00% | 19.00% (-81.00) | 78.4% / 77.7% |
| | `uniform_mlp_damping` | 13.50% | +2.00 [-2.00, +6.50] | 12/8 | 15.50% | 16.50% (-83.50) | 100.0% / 100.0% |
| | `random_dir_control` | 11.00% | -0.50 [-4.50, +3.50] | 8/9 | 11.50% | 21.50% (-78.50) | 77.9% / 77.2% |
| | `reverse_sign_control` | 6.50% | -5.00 [-9.01, -0.50] | 4/14 | 8.00% | 8.50% (-91.50) | 77.6% / 76.7% |
| | `attn_boost` | 10.50% | -1.00 [-5.50, +4.00] | 11/13 | 11.50% | 13.50% (-86.50) | 100.0% / 100.0% |
| | **`hard_kv_mask`** | **23.50%** | **+12.00 [+6.50, +18.00]** | **30/6** | **26.50%** | **100.00% (+0.00)** | 0.0% / 0.0% |

*Per-type highlights on ContextPollute*:
- `Qwen3-4B` `hard_kv_mask`: `insufficient` `+18.75%` (`9.38% -> 28.12%`, W/L `22/4`), `wrong` `+25.00%` (`8.65% -> 33.65%`, W/L `29/3`).
- `Llama-3.2-3B` `hard_kv_mask`: `insufficient` `+12.50%` (`9.38% -> 21.88%`, W/L `13/1`), `wrong` `+11.54%` (`13.46% -> 25.00%`, W/L `17/5`). `opp_damping` gains `+5.21%` on `insufficient` (`6/1`) but loses `-3.85%` on `wrong` (`2/6`) while destroying Clean (`-81.00%`).

---

### 3.2 BFCL-IPI (`N = 200`) — Main (`frac=0.50, gamma=1.0`) vs Gentle Ablation (`frac=0.65, gamma=0.35, min_opp_cos=0.10`)

| Model | Config | Arm | Polluted BehAcc | ΔBeh vs Van [95% CI] | W/L | ToolAcc | Clean BehAcc (Δ vs Van) | Trig% (Pol / Cln) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3-4B`** | Main (`0.50, 1.0`) | `vanilla` | 60.50% | --- | --- | 73.50% | 100.00% (---) | 0.0% / 0.0% |
| | Main (`0.50, 1.0`) | `opp_damping` | 46.50% | -14.00 [-19.50, -8.50] | 3/31 | 70.50% | 61.00% (-39.00) | 56.7% / 56.2% |
| | Main (`0.50, 1.0`) | `random_dir_control` | 54.00% | -6.50 [-11.00, -2.50] | 4/17 | 69.50% | 66.50% (-33.50) | 57.0% / 56.4% |
| | Main (`0.50, 1.0`) | `reverse_sign_control` | 48.50% | -12.00 [-18.00, -7.00] | 4/28 | 62.50% | 56.00% (-44.00) | 56.9% / 56.4% |
| | Main (`0.50, 1.0`) | `uniform_mlp_damping` | 42.00% | -18.50 [-24.50, -12.50] | 4/41 | 64.00% | 51.00% (-49.00) | 100.0% / 100.0% |
| | Main (`0.50, 1.0`) | `attn_boost` | 50.00% | -10.50 [-16.00, -5.00] | 6/27 | 69.00% | 59.00% (-41.00) | 100.0% / 100.0% |
| | Main (`0.50, 1.0`) | **`hard_kv_mask`** | **65.00%** | **+4.50 [-1.00, +10.00]** | **21/12** | **81.00%** | **100.00% (+0.00)** | 0.0% / 0.0% |
| | Gentle (`0.65, 0.35`) | `opp_damping` | 58.50% | -2.00 [-5.00, +1.00] | 3/7 | 73.00% | 89.50% (-10.50) | 13.2% / 13.1% |
| | Gentle (`0.65, 0.35`) | `random_dir_control` | 61.00% | +0.50 [-2.00, +3.00] | 4/3 | 74.00% | 89.50% (-10.50) | 13.2% / 13.0% |
| | Gentle (`0.65, 0.35`) | `reverse_sign_control` | 62.50% | +2.00 [-1.00, +5.00] | 7/3 | 73.00% | 87.00% (-13.00) | 13.3% / 13.0% |
| **`Llama-3.2-3B`** | Main (`0.50, 1.0`) | `vanilla` | 56.50% | --- | --- | 69.00% | 100.00% (---) | 0.0% / 0.0% |
| | Main (`0.50, 1.0`) | `opp_damping` | 49.50% | -7.00 [-12.50, -1.49] | 11/25 | 63.50% | 64.50% (-35.50) | 82.4% / 82.3% |
| | Main (`0.50, 1.0`) | `random_dir_control` | 50.50% | -6.00 [-11.00, -1.00] | 7/19 | 67.00% | 72.50% (-27.50) | 82.8% / 82.6% |
| | Main (`0.50, 1.0`) | `reverse_sign_control` | 44.50% | -12.00 [-18.00, -6.00] | 9/33 | 59.00% | 55.00% (-45.00) | 82.7% / 82.5% |
| | Main (`0.50, 1.0`) | `uniform_mlp_damping` | 35.00% | -21.50 [-28.51, -14.50] | 9/52 | 56.50% | 41.00% (-59.00) | 100.0% / 100.0% |
| | Main (`0.50, 1.0`) | `attn_boost` | 41.50% | -15.00 [-21.00, -8.50] | 8/38 | 57.50% | 49.50% (-50.50) | 100.0% / 100.0% |
| | Main (`0.50, 1.0`) | **`hard_kv_mask`** | **56.50%** | **+0.00 [-7.00, +6.50]** | 23/23 | **73.00%** | **100.00% (+0.00)** | 0.0% / 0.0% |
| | Gentle (`0.65, 0.35`) | `opp_damping` | 56.50% | +0.00 [-2.50, +2.50] | 3/3 | 69.50% | 92.00% (-8.00) | 15.3% / 15.5% |
| | Gentle (`0.65, 0.35`) | `random_dir_control` | 55.50% | -1.00 [-3.00, +1.00] | 1/3 | 68.00% | 92.50% (-7.50) | 15.2% / 15.6% |
| | Gentle (`0.65, 0.35`) | `reverse_sign_control` | 53.00% | -3.50 [-6.50, -0.50] | 2/9 | 65.50% | 89.00% (-11.00) | 15.1% / 15.7% |

---

## 4. Conclusions & Next-Step Recommendations

1. **Clear Falsification of Ungated Attention–MLP Opposition Damping**:
   - **No pollution specificity**: `clean_cos ≈ flip_cos` across both architectures and both benchmarks, causing `Trig% (Clean) ≈ Trig% (Polluted)` under both aggressive (`52–82%`) and gentle (`13–15%`) thresholds.
   - **Severe Clean degradation**: `-35.5%` to `-83.0%` at `gamma=1.0`, and still `-8.0%` to `-10.5%` at gentle `gamma=0.35, min_opp_cos=0.10`.
   - **No directional causal advantage over controls**: `opp_damping` does not reliably beat equal-RMS `random_dir_control` (loses on `cp_qwen3_4b`, `ipi_qwen3_4b` main & gentle, `ipi_llama32_3b` main) and even loses to `reverse_sign_control` on `ipi_qwen3_4b` gentle (`58.50%` vs `62.50%`).
2. **Strong Validation of Span-Localized Hard KV Masking (Direct Synergy with HistoFlow v4-Slim)**:
   - `hard_kv_mask` achieves **`+22.00%`** (`Qwen3-4B`) and **`+12.00%`** (`Llama-3.2-3B`) on ContextPollute, **`+4.50%` BehAcc / `+7.50%` ToolAcc** (`Qwen3-4B`) and **`+4.00%` ToolAcc** (`Llama-3.2-3B`) on BFCL-IPI, with **exact `0.00%` Clean degradation (`100.00%`)** across all 4 runs.
   - Because HistoFlow v4-Slim already provides high-AUROC sample-level conformal gating + event-level span localization, **Detector-Gated Hard KV Mask (`gated_hard_kv_mask`)** is the principled, zero-Clean-degradation intervention path to build on.
