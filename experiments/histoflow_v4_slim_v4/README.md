# HistoFlow v4-Slim v4 (Signed Expected Manifold Pull + Whitened Residual)

Zero-extra-parameter upgrade over v3 (`038cdf6`), reusing existing `.npz` caches (zero extra LLM prefill).

## Three Principled Upgrades
1. **Signed Expected Manifold Pull (`pull_l2` / `pull_maha`)**: Averages the signed clean-manifold displacement `(1-t)*(v_pred - v_target)` over antithetic `(z, -z)` and `t` BEFORE taking norms — cancelling zero-mean MC noise on clean points while preserving coherent manifold pull on polluted points.
2. **Shrinkage-Whitened Mahalanobis on Signed Pull (`pull_maha` & `hybrid_maha_l2`)**: Captures cross-feature correlations across the 28 white-box dimensions on the unimodal zero-centered clean pull space (`shrinkage=0.15`), with zero extra neural parameters.
3. **EMA Weights (`ema_decay=0.995`) + `Beta(2.5 / 4.0, 1.0)`**: Reduces training-tail variance on small clean sets (240–892 trajs).

## Run on Existing Caches
```bash
python3 test_v4_slim_cpu.py

python3 run_v4_slim.py \
  --cache /path/to/v3_features_cache_qwen3_4b.npz \
  --out results/histoflow_v4_slim_v4/contextpollute_qwen3_4b.json
```
