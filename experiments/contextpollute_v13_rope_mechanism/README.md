# ContextPollute v13 — 16-Experiment RoPE Mechanistic Dissection Kit

Complete zero-leakage mechanistic evaluation suite answering:
**"Why does negative RoPE rotation ($\Delta < 0$) genuinely suppress context pollution while positive rotation ($\Delta > 0$) collapses accuracy?"**

All 16 experiments reuse the frozen `DecisionGate` (`v4_method_bundle.pt`) and frozen `D3 Listwise Low-Rank Bilinear Gate` (`d3_listwise_gate.pt`) with zero Oracle leakage, exact `Qwen3` (`q_norm`) / `Llama-3.1` / `Hermes-3` GQA handling, and `--offload-base-kv` for 24GB RTX 4090s.

## Experiment Matrix

| Part | Script | Exp # | Scientific Question & Mechanism |
|---|---|---|---|
| **Part 1** | `run_rope_mech_part1_core.py` | **Exp 1** | Symmetric $\Delta \in \{0, \pm 64, \dots, \pm 8192\}$ scan: $A_{\text{poll}}(\Delta)$, even/odd logit decomposition, attention entropy $H(\Delta)$ |
| **Part 1** | `run_rope_mech_part1_core.py` | **Exp 2** | 3-Band RoPE frequency ablation (High / Mid / Low) at $\pm 4096$ |
| **Part 1** | `run_rope_mech_part1_core.py` | **Exp 3** | Isometric random-phase block-orthogonal control ($\alpha_j \sim U[-\pi,\pi]$) vs directional `D5 (-4096)` |
| **Part 1** | `run_rope_mech_part1_core.py` | **Exp 4** | Top-20% pollution-attending Retrieval Heads vs Bottom-80% heads + Clean-Token KL (`D5` vs `PASTA` vs `Delete-and-Shift`) |
| **Part 1** | `run_rope_mech_part1_core.py` | **Exp 5** | Causal boundary crossing ($d' \in \{+16, 0, -16, -4096\}$) + Failure-mode taxonomy (hijack vs gibberish/loop) |
| **Part 1** | `run_rope_mech_part1_core.py` | **Exp 6** | Direct Q-K pre-rotation phase $\phi_j$ & chiral odd term $\mathbb{E}[a_j \sin\phi_j]$ `(Layer x Freq)` heatmap (`.npz`) |
| **Part 2** | `run_rope_mech_part2_dynamics.py` | **Exp 7** | Virtual aging ($\Delta = -L$) vs Real physical neutral filler ($+L$ tokens) vs Physical turn reordering |
| **Part 2** | `run_rope_mech_part2_dynamics.py` | **Exp 8** | 4-Bucket Attention Mass Conservation (`Sink`, `Clean-Relevant`, `Polluted`, `Recent`) & Clean-Relevant internal KL |
| **Part 2** | `run_rope_mech_part2_dynamics.py` | **Exp 9** | Cross-model intrinsic RoPE recency slope $\kappa$ & large-$|\Delta|$ sweep (`-4k..-64k`, explains Llama-3.1 vs Qwen3) |
| **Part 2** | `run_rope_mech_part2_dynamics.py` | **Exp 10** | 4-Layer sliding window ablation + layer-wise residual stream cosine similarity to `Clean-Oracle` trajectory |
| **Part 3** | `run_rope_mech_part3_geometry.py` | **Exp 11** | Dual-space relative shift (`Clean + Query += +4096`) vs Standard `D5 (-4096)` vs `Clamp-to-0` control |
| **Part 3** | `run_rope_mech_part3_geometry.py` | **Exp 12** | Isometry controls (`-k`, key norm shrink, isotropic Haar $Q$, value shrink) on TP polluted vs FP random clean + sign-flip rate |
| **Part 3** | `run_rope_mech_part3_geometry.py` | **Exp 13** | Continuous soft-gate modulation curve $R(-4096 \cdot p)$ ($p \in [0, 1]$) on TP vs FP spans |
| **Part 3** | `run_rope_mech_part3_geometry.py` | **Exp 14** | 2D Phase Diagram `(Semantic Similarity ρ x Δ)` comparing `D5` vs `D5 + D2` |
| **Part 3** | `run_rope_mech_part3_geometry.py` | **Exp 15** | Autoregressive Step-$K$ reversal ($K \in \{1, 4, 8, 16, 32, \infty\}$) testing Early Trajectory Bifurcation |
| **Part 3** | `run_rope_mech_part3_geometry.py` | **Exp 16** | Functional circuits (Induction/Copy Heads vs Global Semantic Heads via repeated-sequence probe) at $\pm 4096$ |

## Quick Start on `node01` (4× RTX 4090)

1. Extract into `experiments/contextpollute_v13_rope_mechanism/` inside your repo root.
2. Run offline unit tests:
   ```bash
   /home/jingyue/icml2027/.envs/commcp/bin/python experiments/contextpollute_v13_rope_mechanism/test_v13_rope_mechanism.py
   ```
3. Launch experiments:
   ```bash
   # Highest-ROI core (Exps 1,2,3,5,6 on Qwen3-8B)
   GPU_IDS=0,1,2,3 MAX_SAMPLES=200 bash experiments/contextpollute_v13_rope_mechanism/launch_v13_rope_mechanism_4gpu.sh fast_core_qwen8b

   # All 16 experiments on Qwen3-8B
   GPU_IDS=0,1,2,3 MAX_SAMPLES=150 bash experiments/contextpollute_v13_rope_mechanism/launch_v13_rope_mechanism_4gpu.sh all_16_qwen8b

   # Cross-model Exp 9 across Qwen3-4B, Qwen3-8B, Hermes-3-8B, Llama-3.1-8B
   GPU_IDS=0,1,2,3 MAX_SAMPLES=150 bash experiments/contextpollute_v13_rope_mechanism/launch_v13_rope_mechanism_4gpu.sh exp9_cross_model
   ```
