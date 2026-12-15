# Detector v3 — 9-Module Individual & Cross-Method Combination Ablation

Zero polluted training samples (One-Class clean-only fit on `train_400` -> blind evaluation on `test_ood_600`, zero seed overlap).

## Covered Modules (All 9 Requested)
- **Round 1**: `R1-2` Causal Sequence Transition Flow (`p(b_i | h_{<i}, c)`), `R1-3` Native Chat Template + Top-k NLL Needle + Exact `Q_last · K_i` Attention + Token Predictive Entropy
- **Round 2**: `R2-1` Logit Lens Cross-Layer KL/JS, `R2-2` Conditional Copula Flow (Rank-Gauss), `R2-3` Mondrian Role-Stratified Conformal Calibration, `R2-4` Denoising Pullback Distance, `R2-5` Head-Level Sparse KV Aggregation
- **Round 3**: `R3-2` Residual-Stream Subspace Leverage Score, `R3-5` Cross-Layer Residual Acceleration & Curvature

## Quick Start
```bash
# Single prefill extracts & caches ALL 6 feature blocks to .npz, then evaluates all 21 arms
bash experiments/contextpollute_detector_v3_ablation/run_master_ablation_one.sh qwen8b
bash experiments/contextpollute_detector_v3_ablation/run_master_ablation_one.sh qwen4b
```
