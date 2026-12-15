# Flow Matching Math Upgrades — Controlled Factorial Ablation

Zero dataset tricks, zero polluted training samples (One-Class clean-only fit on `train_400` -> blind evaluation on `test_ood_600`).

## Ablation Matrix
- **0. `0_baseline_u01`**: Original HistoFlow v2.1 (ReLU, joint 42d, `t ~ U[0, 1]`).
- **1. `1_A_near_t50_95`** / **`2_A_near_t70_95`**: Upgrade A only — Near-data manifold time sampling (`t in [0.50, 0.95]` / `[0.70, 0.95]`).
- **2. `3_B1_factorized_u01`** (+ `3a_B1_dyn_only_u01`): Upgrade B1 only — Independent Dynamics/Struct (26d) & Semantic PCA (16d) flows fused via parameter-free Conformal Fisher's method (`-2 * sum(log p)`).
- **3. `4_B2_exact_cnf_nll`**: Upgrade B2 only — Smooth `SiLU` velocity field + 8-step RK4 backward ODE + exact Jacobian trace `-log p_theta(b | c)`.
- **4. Combinations**: `5_AB1_fact_near_t50` (A + B1), `6_B1B2_fact_exact_cnf` (B1 + B2), `7_AB2_near_plus_cnf` (A + B2), and `8_ALL_fact_near_cnf` (A + B1 + B2).

## Quick Start
```bash
# Extracts hf_attn_dynamics features ONCE and caches to .npz, then runs all 11 arms
bash experiments/contextpollute_histoflow_fm_ablation/run_fm_ablation_one.sh qwen8b
bash experiments/contextpollute_histoflow_fm_ablation/run_fm_ablation_one.sh qwen4b
```
