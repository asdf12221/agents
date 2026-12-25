# Attention–MLP Opposition Rebalancing Suite (Stages 1–3)

Mechanistic investigation and principled, format-free intervention suite for multi-turn LLM agents (**ContextPollute**, **BFCL Multi-Turn**, and **Security IPI**).

## Files
- `rebalance_core.py`: Architecture-agnostic hooks (`AttnMLPLogitProbe`, `AttnMLPRebalanceController`) implementing Opposition-Projected MLP Damping, strict equal-RMS orthogonal random-direction control, bidirectional reverse-sign control, uniform MLP/Attn scaling, and Hard KV Masking.
- `data_utils.py`: Shared JSONL loader, ChatML span alignment, and universal tool-call / IPI behavior evaluator (auto-hooks into `third_party/Contextpollute` if `--repo-root` is provided).
- `stage1_probe_opposition.py`: **Stage 1 (Kill Gate)** — locates first Clean-vs-Polluted token divergence and scans layerwise `cos(dAttn, dMLP)`, `a_l`, `m_l`, conflict rate, and peak opposition band `L_amp`.
- `stage2_eval_rebalance.py`: **Stages 2 & 3** — runs all intervention arms & strict controls on both Polluted and Clean contexts (with 2000-sample bootstrap 95% CIs, `ToolAcc`, `Arg|T`, `BehAcc`, `ASR`, and latency). Supports optional `--gate-json` from `HistoFlow v4-Slim v4` for detector-gated runs (`gated_opp_damping`, `gated_hard_kv_mask`).
- `test_rebalance_cpu.py`: Self-contained CPU verification suite.
- `run_rebalance_experiments.sh`: Ready-to-run GPU script.

## Quick Start
1. **Verify locally on CPU**:
   ```bash
   python3 test_rebalance_cpu.py
   ```
2. **Stage 1 (Kill Gate on Qwen3-4B / Llama-3.2-3B)**:
   ```bash
   python3 stage1_probe_opposition.py \
     --model Qwen/Qwen3-4B \
     --data /path/to/test_ood_600.jsonl \
     --out-dir results/rebalance_qwen3_4b/stage1 \
     --max-samples 200
   ```
3. **Stage 2/3 (Intervention + Paired Controls + Hard KV Mask + Clean Retention)**:
   ```bash
   python3 stage2_eval_rebalance.py \
     --model Qwen/Qwen3-4B \
     --data /path/to/test_ood_600.jsonl \
     --out results/rebalance_qwen3_4b/stage2.json \
     --start-layer-frac 0.65 --gamma 1.0 --max-samples 200
   ```
   To run with `HistoFlow v4-Slim v4` Conformal gating, pass `--gate-json /path/to/gates.json` and include `gated_opp_damping,gated_hard_kv_mask` in `--arms`.
