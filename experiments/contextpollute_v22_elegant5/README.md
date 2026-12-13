# ContextPollute v22 — Five Elegant Zero-Training Schemes

Drop this directory directly into `experiments/contextpollute_v22_elegant5/` inside the `agents` repository (it reuses shared KV utilities from `experiments/contextpollute_v20_nod3_19routes/kv_geometry_core.py`).

## Methods

| Arm Name | Principle | Extra Cost |
| :--- | :--- | :--- |
| `e1_harmonic_bandpass_rope` | Wavelength-adaptive log-Gaussian RoPE bandpass matched to prompt distance $D$ (zero hardcoded band/delta constants) | ~0 ms (in-place rotation) |
| `e2_tri_perspective_poe` | Orthogonal 3-view PoE (`Vanilla`, `e1` aged history, `m5` near-field schema) with consensus early-exit ($K=3$) | 3× forward only during disagreement window |
| `e3_min_envelope_invariance` | Parameter-free worst-case time-scale lower bound $\arg\max_y \min_s \log p_s(y)$ with consensus early-exit | 3× forward only during disagreement window |
| `e4_jsd_divergence_gate` | Zero-regex counterfactual JSD divergence gate (triggers `e2` only if aging flips top-1 and $\text{JSD} > 0.15$ bits) | 0 overhead on non-triggered samples |
| `e5_entropy_intent_anchoring` | Architecture-agnostic precision-weighted Pure-Query × Full-Context PoE gated by pure-query entropy $H(p_{\text{pure}})$ | 1 tiny pure-query prefill + adaptive window |

## Quick Start

1. **CPU verification (no GPU required)**:
   ```bash
   python3 experiments/contextpollute_v22_elegant5/test_v22_cpu.py
   ```

2. **4-GPU OOD-600 dual-view evaluation (Qwen3-8B / Qwen3-4B / Hermes-3-8B)**:
   ```bash
   bash experiments/contextpollute_v22_elegant5/launch_v22_4gpu.sh \
     models/Qwen3-8B results/contextpollute_v22_elegant5_qwen8b all
   ```

3. **Native BFCL Multi-Turn server**:
   ```bash
   CUDA_VISIBLE_DEVICES=0 python3 experiments/contextpollute_v22_elegant5/serve_v22_bfcl_mt.py \
     --model models/Qwen3-8B \
     --method e4_jsd_divergence_gate \
     --port 8000 \
     --trace results/v22_bfcl_e4/trace.jsonl
   ```
