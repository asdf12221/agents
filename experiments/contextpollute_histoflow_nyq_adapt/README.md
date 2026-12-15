# HistoFlow + Minimal Nyquist-Adaptive RoPE (Modules #2 & #5 Only)

Minimal one-shot prefill-time KV rotation driven by One-Class HistoFlow v2.1 conformal p-values.

## Retained Modules
- **Module #2 (Nyquist Low-Pass Non-Aliasing Gate)**: `g_k = sigmoid(3.0 * (ln(lambda_k) - ln(2 * |delta|)))`, rotating only low-frequency semantic channels while leaving high-frequency copy channels intact.
- **Module #5 (Adaptive Shift Magnitude)**: `delta = -clip(2.0 * query_pos, 4096.0, 16384.0)`.

## Removed Modules
- No Module #1 (no 12-step decode window, no inverse rotation — one-shot permanent rotation).
- No Module #3 (no Markov last-turn lock or conditional unlock).
- No Module #4 (no sigmoid soft weighting — clean hard threshold `p_i < alpha`).

## Quick Start
```bash
# Single model (auto-reuses existing v2.1/v2.2/d5_rope checkpoint for qwen8b/qwen4b)
bash experiments/contextpollute_histoflow_nyq_adapt/run_histoflow_nyq_adapt_one.sh qwen8b

# All 5 models
bash experiments/contextpollute_histoflow_nyq_adapt/run_histoflow_nyq_adapt_5models.sh
```
