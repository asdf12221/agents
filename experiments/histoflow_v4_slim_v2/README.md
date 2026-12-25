# HistoFlow v4-Slim v2 (Shift-Invariant Upgrade)

Drop-in replacement for `experiments/histoflow_v4_slim/` running directly on your existing `v3_features_cache_*.npz` caches (**zero extra LLM prefill**).

## What Changed vs v1 (`2a56822`)
1. **Peer-Centered Residual Flow (`delta` / `delta_noc`)**: Replaces high-dim `med_{-i}` concatenation with `b_tilde_i = b_n_i - med_{-i}(b_n)`. Same ~30K parameter budget as `single_point`, exact per-trajectory/domain translation invariance, and no high-dim condition overfitting on OOD seeds.
2. **Within-Trajectory Relative Peak (`peak_margin` / `peak_z`)**: Replaces raw `max_i s_i` with `max_i (s_i - med_{j != i} s_j)` (and MAD-normalized `peak_z`), cancelling length and domain baseline drift to keep Split Conformal `CleanFPR` calibrated.
3. **Robust Scaling + Soft Clipping + AdamW/Cosine**: Median/MAD scaling with `tanh` soft-clipping (`limit=8.0`) + `AdamW(wd=1e-4)` + cosine LR schedule.
4. **Zero-Retrain Target-Clean Recalibration (`run_v4_slim_transfer.py`)**: Evaluates both strict Zero-Shot and `N=50` unlabeled clean target recalibration (frozen Flow weights).

## Quick Commands (Reuse Existing Caches)
```bash
# 1. CPU smoke & shift-invariance test
python3 test_v4_slim_cpu.py

# 2. ContextPollute / BFCL in-domain (reuses existing .npz cache, ~2 min on GPU)
python3 run_v4_slim.py \
  --cache /path/to/v3_features_cache_qwen3_4b.npz \
  --out results/histoflow_v4_slim_v2/contextpollute_qwen3_4b.json \
  --include-d5

# 3. Cross-domain transfer (Zero-Shot + Zero-Retrain N=50 Recalibration)
python3 run_v4_slim_transfer.py \
  --src-cache /path/to/v3_features_cache_qwen3_4b.npz \
  --tgt-cache /path/to/bfcl_mt_cache_qwen3_4b.npz \
  --out results/histoflow_v4_slim_v2/bfcl_mt_transfer_qwen3_4b.json \
  --n-recal-trajs 50 --include-d5
```
