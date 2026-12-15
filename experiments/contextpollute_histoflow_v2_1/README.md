# HistoFlow v2.1: Pure Flow-CAD Calibration + 5-Model Closed-Loop HistoFlow-PVM

Upgrades HistoFlow v2 based on Qwen3-8B OOD-600 diagnostics and extends cleanly to all 5 models (`Qwen3-8B`, `Qwen3-4B`, `Hermes-3-Llama-3.1-8B`, `Qwen3-1.7B`, `Llama-3.1-8B-Instruct`).

## Fixes in v2.1
1. **Pure Flow-CAD Conformal Calibration (`schema_boost=0.0, state_boost=0.0`, `w_origin=0.20, w_current=0.80`)**:
   - Eliminates the regex `state_boost` false-positive spikes on clean turns that diluted v2's `TPR@10%FPR` (`0.570 -> 0.417`) and `Hit@1` (`72.2% -> 64.2%`).
2. **Multi-Threshold Single-Pass Closed-Loop PVM (`run_histoflow_pvm_eval.py`)**:
   - Computes per-span conformal p-values once per `(sample, view)` and sweeps `histoflow_nyquist_t25`, `histoflow_nyquist_t35`, `histoflow_nyquist_t45`, and `histoflow_fullband_t35` alongside `vanilla` and `pvm_markov_strict` to trace the exact Polluted-vs-Clean Pareto frontier.
3. **Preserves Production Fixes**:
   - Chunked fp32 NLL calculation (prevents 5GB OOM on 150k vocab), `--repo-root third_party/Contextpollute`, `--max-length 16384`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, and checkpoint auto-resume.

## Quick Start (from repo root)
Unzip into `experiments/contextpollute_histoflow_v2_1/`, then:

```bash
# 1. CPU verification
python3 experiments/contextpollute_histoflow_v2_1/test_histoflow_v2_cpu.py

# 2. Run all 5 models (Stage 1 Detector + Stage 2 4-GPU Closed-Loop PVM)
GPU_IDS="4,5,6,7" bash experiments/contextpollute_histoflow_v2_1/run_histoflow_v2_1_5models.sh

# Or run a single model (e.g., Qwen3-4B on GPUs 0,1,2,3)
GPU_IDS="0,1,2,3" bash experiments/contextpollute_histoflow_v2_1/run_histoflow_v2_1_one.sh models/Qwen3-4B qwen4b
```
