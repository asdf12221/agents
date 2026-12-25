# HistoFlow v4-Slim v3 (Residual-Standardized + Clean-Manifold Projection)

Zero-extra-parameter upgrade over v2 (`32a9454`), reusing existing `.npz` caches (zero extra LLM prefill).

## Targeted Improvements (All CPU Stress-Tested)
1. **Per-Coordinate Clean Residual Standardization + One-Sided Excess (`sum_excess` / `l2_excess` / `topk_excess`)**: Standardizes each feature's velocity residual against its own clean `(res_med_q, res_mad_q)` via `ReLU((r_q - res_med_q) / res_mad_q)` so unpredictable noisy white-box dimensions cannot drown out sharp predictable ones.
2. **Clean-Manifold Projection Residual (`x1_proj`)**: Evaluates `|b_hat_t - b| = (1 - t) * |v_pred - v_target|` while keeping standard unweighted `Uniform(0, 1)` Flow Matching training (preventing the near-data `x_t` identity shortcut).
3. **Antithetic Variates (`z`, `-z`) + `soft_margin` (beta = 0.5)**: Cuts Monte Carlo scoring variance at zero extra compute cost and smoothly balances `raw_max` (short-trajectory `TrAUC`) vs `peak_margin` (OOD `CleanFPR`).

## Run on Existing Caches
```bash
python3 test_v4_slim_cpu.py

python3 run_v4_slim.py \
  --cache /path/to/v3_features_cache_qwen3_4b.npz \
  --out results/histoflow_v4_slim_v3/contextpollute_qwen3_4b.json
```
