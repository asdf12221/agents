"""Round-2 mechanism-native DL methods (small-model first: Qwen3-4B & Qwen3-1.7B).

Zero-training methods:
  - V2_eq_rope     : Zero-Bias Equilibrium RoPE Solver (DEQ fixed-point secant solver)
  - V2_mirror_rope : Mirror RoPE Marginalized Decoding (exact +R / -R cancellation)
  - V2_mid_cfg     : Mid-Layer Suffix CFG (norm-preserving differential amplification)
  - V2_mlp_gain    : Late-MLP Loop-Gain Damping + Pivot Skip-Anchor
  - V2_m7_fixed    : Fixed-lambda M7 Debiasing (bypassing softmax saturation)

Lightweight trained methods:
  - V2_rope_stn    : Differentiable RoPE-STN (predicts continuous layout equilibrium alpha)
  - V2_neural_ctrl : Shared-Weight Neural Layer-Wise Feedback Controller (L_pivot -> N)
  - V2_alibi_inv   : Learned ALiBi-Inverse Attention Bias Kernel (order-equivariant)
"""

ZERO_TRAIN_V2 = (
    "V2_eq_rope",
    "V2_mirror_rope",
    "V2_mid_cfg",
    "V2_mlp_gain",
    "V2_m7_fixed",
)

TRAINED_V2 = (
    "V2_rope_stn",
    "V2_neural_ctrl",
    "V2_alibi_inv",
)

ALL_V2_METHODS = ZERO_TRAIN_V2 + TRAINED_V2
