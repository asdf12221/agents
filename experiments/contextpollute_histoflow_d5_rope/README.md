# HistoFlow + Original D5 RoPE (`-4096` Permanent Isometric Shift)

Directly replaces supervised D3 with our One-Class **HistoFlow** detector and plugs into your **exact original v9/v10 D5 RoPE** operator (`apply_d5_rope_time_shift_inplace`, `delta_pos=-4096.0`, `start_layer_frac=0.15` — **no Nyquist filter, no step-12 reversal, no PVM Markov decay**).

## Evaluated Arms (Single Prefill + Single Detector Pass)
- `vanilla`: unmodified frozen LLM
- `hf_d5_p05`: Original D5 (`-4096`, `prob=1.0`) on spans with conformal $p < 0.05$
- `hf_d5_p10`: Original D5 (`-4096`, `prob=1.0`) on spans with conformal $p < 0.10$
- `hf_d5_p20`: Original D5 (`-4096`, `prob=1.0`) on spans with conformal $p < 0.20$
- `hf_d5_p35_soft`: Original D5 (`-4096 * w_i`) with smooth sigmoid weights $w_i(p_i; \alpha=0.35)$
- `hf_d5_top1_p10`: Original D5 (`-4096`, `prob=1.0`) on at most Top-1 span if $\min(p) < 0.10$

## Quick Start (from repo root)
Unzip into `experiments/contextpollute_histoflow_d5_rope/`, then:

```bash
# 1. CPU verification
python3 experiments/contextpollute_histoflow_d5_rope/test_histoflow_d5_cpu.py

# 2. Run all 5 models (reuses existing v2.1 checkpoints for qwen8b / qwen4b!)
GPU_IDS="4,5,6,7" bash experiments/contextpollute_histoflow_d5_rope/run_histoflow_d5_5models.sh
```
