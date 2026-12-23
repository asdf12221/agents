"""Mechanism-driven source-control methods derived from F1-F15 findings.

Selected methods:
  - M1  (antagonistic_residual_flow): One-Class FM on late Attn-vs-MLP co-evolution.
  - M2  (flow_gated_suffix_rope): Flow-gated reversible Suffix-only RoPE alignment.
  - M3  (parallel_branch_rope): Zero-training parallel virtual RoPE + block-diagonal mask.
  - M3b (counterfactual_bridge_flow): Counterfactual bridge flow (q_null -> q) with RoPE aug.
  - M6  (antagonism_gated_mlp_damping): Zero-training cosine-antagonism late-MLP damping.
  - M7  (adaptive_neutral_debiasing): Zero-training Jq-adaptive neutral-query debiasing.
"""

ALL_METHODS = (
    "M1_antagonistic_flow",
    "M2_flow_gated_rope",
    "M3_parallel_rope",
    "M3b_bridge_flow",
    "M6_mlp_damping",
    "M7_neutral_debias",
)

ZERO_TRAIN_METHODS = (
    "M3_parallel_rope",
    "M6_mlp_damping",
    "M7_neutral_debias",
)

TRAINED_METHODS = (
    "M1_antagonistic_flow",
    "M2_flow_gated_rope",
    "M3b_bridge_flow",
)
