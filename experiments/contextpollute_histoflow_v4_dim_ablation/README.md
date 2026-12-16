# HistoFlow v4 (V10 Dual-View) Dimensionality & Latency Ablation

Fixes the winning `V10_dual_Point_Seq` architecture and evaluates 8 dimensionality tiers from **12d** to **71d** using existing `v3_features_cache_<tag>.npz` files (zero extra LLM prefill), logging both OOD-600 accuracy and exact CNF inference latency (`ms/traj`).

## Tiers
- `D1_12d_dyn_only` (12d): `dyn_v2` only
- `D2_24d_clean_svd` (24d): Clean-train-only per-block SVD compression (`8 + 8 + 8`) of 71d
- `D3_26d_struct_dyn` (26d): `14 struct + 12 dyn_v2` (no PCA, no v3 extra)
- `D4_28d_whitebox_phys` (28d): Pure frozen-LLM internal physics (`12 dyn_v2 + 11 R1-3 + 5 R3-5`, zero text rules / PCA)
- `D5_36d_compact_3blk` (36d): `14 struct + 17 (dyn_v2 + R3-5) + 5 top-PCA`
- `D6_42d_base_v2` (42d): Classic `base_v2` (`14 struct + 12 dyn_v2 + 16 PCA`)
- `D7_58d_lean` (58d): `14 struct + 28 (dyn_v2 + R1-3 + R3-5) + 16 PCA`
- `D8_71d_full_V10` (71d): Full `V10` upper-bound reference

## Run
```bash
GPU_ID=4 bash contextpollute_histoflow_v4_dim_ablation/run_dim_ablation_5models.sh
```
