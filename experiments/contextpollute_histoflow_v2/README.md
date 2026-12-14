# HistoFlow v2: Multi-Layer Internal Dynamics + Closed-Loop HistoFlow-PVM

HistoFlow v2 upgrades v1 based on OOD-600 Qwen3-8B empirical findings and integrates directly with `v22.5` Reversible $SO(2)$ RoPE Positional Virtual Memory.

## Key Upgrades over v1
1. **Free Multi-Layer Internal Dynamics (`feature_extractor_v2.py`, `hf_attn_dynamics`)**:
   - Single prefill pass ($O(L)$ memory, no `output_attentions=True` OOM): extracts per-span token surprisal (NLL mean/p90/max + trajectory/previous-turn jumps), multi-layer centered hidden-state intent alignment + depth slope, and prefix-centered KV Key-to-Last-Key cosine & K/V norm ratios.
2. **Precision-Gated Conformal Calibration (`flow_detectors_v2.py`)**:
   - Replaces v1's fixed 30% rule blend (which diluted `TPR@10%FPR` from `0.418 -> 0.343`) with hard-violation gating (`schema >= 0.5` or `state >= 0.8`), preserving Flow-CAD's top-rank precision.
3. **Zero-OOD Leave-One-Out Counterfactual Localization (`counterfactual_localizer_v2.py`)**:
   - Removes v1's synthetic placeholder template (which caused Qwen3-8B OOD degradation `51.2% -> 29.0%`) in favor of pure structural LOO deletion + Dependency Graph ancestor credit.
4. **Closed-Loop `HistoFlow-PVM` (`run_histoflow_pvm_eval.py`)**:
   - Exports `histoflow_v2_ckpt.pt`, maps calibrated conformal p-values to continuous RoPE aging weights $w_i \in [0, 1]$ (with strict Markov last-turn protection `w_last = 0.0`), and evaluates 5 arms on blind OOD-600: `vanilla`, `pvm_markov_strict`, `histoflow_fullband_rev`, `histoflow_nyquist_rev`, and `histoflow_markov_fusion`.

## Quick Start (from repo root)
Unzip into `experiments/contextpollute_histoflow_v2/`, then:

```bash
# 1. CPU unit & end-to-end verification
python3 experiments/contextpollute_histoflow_v2/test_histoflow_v2_cpu.py

# 2. Full Qwen3-8B Stage 1 (Detector + Per-Pollution-Type) + Stage 2 (4-GPU Closed-Loop PVM OOD-600)
bash experiments/contextpollute_histoflow_v2/run_histoflow_v2_qwen8b.sh
```
