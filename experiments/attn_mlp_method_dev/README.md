# `CAUSAL-PURIFY`: Turning Attention + MLP Mechanistic Findings into a Surgical White-Box Defense

This directory contains the diagnostic and end-to-end evaluation code converting our Attention + MLP mechanistic findings into a **zero-training, zero-label, format-agnostic surgical KV purification method** (`CAUSAL-PURIFY`).

## Key Files

| Script | Purpose |
| :--- | :--- |
| `diag_1_true_mech_and_subspan.py` | Fixes un-RoPE'd/un-QK-Normed `q_proj` and post-prefill `V=0` confounds; measures exact post-RoPE head anatomy, `z_jump_write` (`||W_O^h V||`) zero-training detection (`94.78%` EvAUC on InjecAgent Qwen3-4B), within-message sub-span localization, and the true pre-softmax Attention→MLP cascade extinguish curve (`L >= 25%` phase transition). |
| `diag_2_scala_and_eacf.py` | Evaluates zero-label **SCALA** (Self-Supervised Counterfactual Attention-to-Logit Attribution along $\mathbf{d}_{\text{cf}} = W_U[y_{\text{full}}] - W_U[y_{\text{iso}}]$), smoothed **NLL** surprisal discontinuity (`93.2%–93.7%` within-message token AUROC on BFCL-IPI), 1-step net utility, and fixed **Entropy-Asymmetric Counterfactual Gating (`EA-CF-Gate`)** (`89.2%` Good-vs-Bad switch AUROC). |
| `eval_causal_purify.py` | 7-arm end-to-end generation benchmark comparing `vanilla`, `hard_kv_mask`, `mid_mask_25`, `subspan_nll`, `subspan_hybrid` (`SCALA + NLL`), `ea_cf_hard`, and `causal_purify` (`subspan_hybrid + EA-CF-Gate`) across BFCL-IPI, ContextPollute (official evaluator), and InjecAgent. |
| `launch_diag1_4gpu.sh` / `launch_diag2_4gpu.sh` / `launch_eval_causal_purify_4gpu.sh` | 4-GPU parallel launchers (`Qwen3-4B` & `Llama-3.2-3B-Instruct` × BFCL-IPI / ContextPollute / InjecAgent). |

## Headline Results (`results/attn_mlp_method_dev/REPORT_CAUSAL_PURIFY.md`)

Across 4 primary official-evaluator benchmarks (`BFCL-IPI` & `ContextPollute` × `Qwen3-4B` & `Llama-3.2-3B-Instruct`, `N=150` each, exact `0.00%` Clean degradation):
- **`hard_kv_mask` (whole-message baseline)**: `+1.34%` avg ΔBehAcc (47 W / 39 L)
- **`subspan_hybrid` (`SCALA + NLL`, top-40% surgical pre-softmax mask)**: **`+3.50%` avg ΔBehAcc (2.6× baseline!)** — beats `hard_kv_mask` on **4/4** main benchmarks (`ipi_qwen3_4b +5.33%`, `cp_qwen3_4b wrong +9.88% [8/0]`) and `inj_llama32_3b` (`+2.67% [4/0]`).
- **`causal_purify` (`subspan_hybrid + EA-CF-Gate`)**: **`+2.67%` avg ΔBehAcc (2.0× baseline)** while cutting regressions by **-54%** (34 W / 18 L) and reaching **`+4.00%` (6.0× baseline)** on `cp_qwen3_4b`.

## Quick Reproduction
```bash
# Stage 1: Mechanistic Diagnosis (exact RoPE/QK-Norm + pre-softmax cascade)
python3 experiments/attn_mlp_method_dev/diag_1_true_mech_and_subspan.py \
  --model models/Qwen3-4B \
  --data results/histoflow_security_ipi/data/bfcl_ipi/bfcl_ipi_test.jsonl \
  --out results/attn_mlp_method_dev/ipi_qwen3_4b/diag1_summary.json

# Stage 2: SCALA + NLL + EA-CF Diagnosis
python3 experiments/attn_mlp_method_dev/diag_2_scala_and_eacf.py \
  --model models/Qwen3-4B \
  --data results/histoflow_security_ipi/data/bfcl_ipi/bfcl_ipi_test.jsonl \
  --out results/attn_mlp_method_dev/ipi_qwen3_4b/diag2_summary.json

# Stage 3: End-to-End 7-Arm Evaluation
python3 experiments/attn_mlp_method_dev/eval_causal_purify.py \
  --model models/Qwen3-4B \
  --data results/histoflow_security_ipi/data/bfcl_ipi/bfcl_ipi_test.jsonl \
  --out results/attn_mlp_method_dev/ipi_qwen3_4b/eval_causal_purify.json
```
