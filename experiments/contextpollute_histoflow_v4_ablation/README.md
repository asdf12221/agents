# HistoFlow v4 Grand Synthesis 12-Arm Selection Ablation

Orthogonally combines the proven winners from **FM Math Upgrades (`8_ALL`)** and **Detector v3 (`Native Chat Template + ALL_5_blocks / Lean + Copula + CausalSeq`)**, while removing proven negative-gain modules (`Pullback`, `Mondrian`).

## Zero Extra LLM Prefill
Directly loads the existing `results/detector_v3_master_ablation_<tag>/v3_features_cache_<tag>.npz` files (no LLM forward pass needed).

## Quick Start
```bash
# Single model (e.g., qwen8b)
GPU_ID=4 bash contextpollute_histoflow_v4_ablation/run_v4_ablation_one.sh qwen8b

# All 5 models + automatic 5-model macro leaderboard
GPU_ID=4 bash contextpollute_histoflow_v4_ablation/run_v4_ablation_5models.sh

# Re-print 5-model macro leaderboard anytime
python3 contextpollute_histoflow_v4_ablation/run_v4_ablation.py --aggregate-root results
```

## 12 Arms Covered
- `V0_v3_base`: `base_v2` (native template) + `u01`
- `V1_v3_ALLf`: `ALL_5_blocks` (71d) + `u01`
- `V2_lean_u01`: `Lean` (`base_v2 + R1-3 + R3-5`, 58d) + `u01`
- `V3_ALLf_FM8_t50`: `ALL_5_blocks` + 3-Block Factorized Flow + Exact CNF NLL + `t50_95`
- `V4_ALLf_FM8_t70`: `ALL_5_blocks` + 3-Block Factorized Flow + Exact CNF NLL + `t70_95`
- `V5_lean_FM8_t70`: `Lean` (58d) + 3-Block Factorized Flow + Exact CNF NLL + `t70_95`
- `V6_ALLf_FM8_Cop`: `ALL_5_blocks` + `FM8 (t70)` + Rank-Gauss Copula (`R2-2`)
- `V7_lean_FM8_Cop`: `Lean` (58d) + `FM8 (t70)` + Rank-Gauss Copula (`R2-2`)
- `V8_ALLf_FM8_Seq`: `ALL_5_blocks` + `FM8 (t70)` + Causal Sequence Encoder (`R1-2`)
- `V9_ALLf_FM8_CopSeq`: `ALL_5_blocks` + `FM8 (t70)` + Copula + CausalSeq
- `V10_dual_Point_Seq`: Unsupervised clean-cal z-score fusion `0.5*z(V6) + 0.5*z(V8)`
- `V11_decoupled_Gate_Loc`: Decoupled deployment (Gate = `V8 CausalSeq`, Localize = `V10`)
