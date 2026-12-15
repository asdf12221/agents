# HistoFlow v2.2: Conformal Conditional Last-Turn Unlock + 5-Model Closed-Loop PVM

Upgrades HistoFlow v2.1 by replacing the unconditional `w_last = 0.0` lock with **Conformal Conditional Last-Turn Unlock**:
- Earlier historical turns use `alpha_thresh = 0.35`.
- The latest historical turn stays locked at `w_last = 0.0` unless Flow-CAD flags it as a **high-confidence conformal anomaly** (`p_last < 0.05` or `p_last < 0.10`), guaranteeing at most a 5%–10% false-unlock rate on clean trajectories while catching late-turn pollution that `w_last=0` previously missed (especially on Qwen3-4B).
- **Zero retraining for `qwen4b` & `qwen8b`**: automatically reuses `results/histoflow_v2_1_{tag}/histoflow_v2_1_{tag}_ckpt.pt` if present.

## Quick Start (from repo root)
Unzip into `experiments/contextpollute_histoflow_v2_2/`, then:

```bash
# 1. CPU verification
python3 experiments/contextpollute_histoflow_v2_2/test_histoflow_v2_cpu.py

# 2. Run all 5 models (starts with qwen4b & qwen8b reusing v2.1 ckpts, then hermes3_8b, qwen1_7b, llama31_8b)
GPU_IDS="4,5,6,7" bash experiments/contextpollute_histoflow_v2_2/run_histoflow_v2_2_5models.sh
```
