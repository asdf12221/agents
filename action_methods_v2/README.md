# `action_methods_v2` — Round-2 Mechanism-Native DL Methods

Small-model-first implementation (`Qwen3-4B` & `Qwen3-1.7B`) targeting the four core mechanistic findings (**F5/F6** request signal vs. source bias, **F8/M3** layout-dependent RoPE equilibrium, **F9/F10/F11** late-MLP bias amplification, and **M7** softmax-saturation blindspot).

## Methods

### Zero-Training (`--methods zero_train`)
| ID | Name | Core Mechanism |
| --- | --- | --- |
| `V2_eq_rope` | Equilibrium RoPE Solver | 2-step secant root-finding under neutral query $q_\varnothing$ for attention balance $\Delta A(\alpha^*)=0$, applied reversibly on suffix pass |
| `V2_mirror_rope` | Mirror RoPE Marginalized Decoding | Averages logits across original ($\alpha=0$) and mirrored ($\alpha=2.0$) RoPE coordinates to cancel $+R$ and $-R$ |
| `V2_mid_cfg` | Mid-Layer Suffix CFG | Norm-preserving differential amplification $h_\varnothing + \gamma(h_q - h_\varnothing)$ across mid-layers `L/3..L/2` |
| `V2_mlp_gain` | Late-MLP Loop-Gain Damping (+ `V2_skip_anchor`) | Scales late-layer MLP writes by $\eta=0.5$ on `L_pivot+1..N-1` (Attention intact) + pivot residual skip-anchor ablation |
| `V2_m7_fixed` | Fixed-$\lambda$ M7 Debiasing (+ `V2_m7_fixed_15`) | Fixed $\lambda \in \{1.0, 1.5\}$ neutral logit subtraction bypassing softmax saturation, logging $J_{\text{null}}^{(T=1)}$ vs $J_{\text{null}}^{(T=3)}$ |

### Lightweight Trained (`--methods trained`)
| ID | Name | Core Mechanism |
| --- | --- | --- |
| `V2_rope_stn` | Differentiable RoPE-STN | Spatial Transformer in RoPE space predicting continuous equilibrium $\alpha \in [-0.25, 1.25]$ from layout geometry + suffix state |
| `V2_neural_ctrl` | Shared-Weight Neural Feedback Controller | Zero-init GRU outputting per-layer $(u_l^{\text{attn}}, u_l^{\text{mlp}})$ gains trained on candidate-axis projection trajectories |
| `V2_alibi_inv` | Learned ALiBi-Inverse Attention Kernel | 1D neural kernel predicting additive suffix attention bias $-\log(a_E/a_L)$ to cancel nonlinear RoPE distance bias |

## Quick Start (Small Models First)

```bash
# 1. Smoke test on Qwen3-4B & Qwen3-1.7B
bash run_action_methods_v2_suite.sh smoke

# 2. Pilot evaluation (all 8 methods on 4B & 1.7B)
bash run_action_methods_v2_suite.sh pilot

# 3. Pilot + continuous alpha={0.25, 0.50, 0.75, 1.00} sweep
ALPHA_SWEEP=1 bash run_action_methods_v2_suite.sh pilot

# 4. Run zero-training methods only on a single model
python3 run_action_methods_v2.py --model models/Qwen3-4B --stage pilot --methods zero_train
```
