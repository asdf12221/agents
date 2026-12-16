#!/usr/bin/env bash
set -euo pipefail

# P1 Recovery & Synthetic microbenchmark Launcher (Modules G & H)
# Profiles 2K / 4K / 8K / 16K / 32K x Batch 1 / 4 / 8 on GPU + BF16/FP16 Inverse RoPE & Clean-KL
PYTHON="${PYTHON:-python3}"
GPU_ID="${GPU_ID:-0}"
OUT_DIR="${OUT_DIR:-results/icml_suite_p1_recovery_profile}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4

mkdir -p "${OUT_DIR}"

echo "=== [1/2] Module G: Entity-Recovery Benchmark + BF16/FP16 Inverse RoPE & Clean-KL ==="
"${PYTHON}" "${SCRIPT_DIR}/exp_fg_generalization_recovery.py" \
  --out_dir "${OUT_DIR}" \
  --n_entity_samples 100 \
  2>&1 | tee "${OUT_DIR}/module_g.log"

echo "=== [2/2] Module H: Synthetic microbenchmark (2K-32K x Batch 1/4/8) ==="
"${PYTHON}" "${SCRIPT_DIR}/exp_h_sys_profiler.py" \
  --out_dir "${OUT_DIR}" \
  --ctx_lens "2048,4096,8192,16384,32768" \
  --batch_sizes "1,4,8" \
  --num_layers 32 \
  --num_kv_heads 8 \
  --head_dim 128 \
  2>&1 | tee "${OUT_DIR}/module_h.log"

echo "[DONE] P1 Recovery & System Cost Profiler finished -> ${OUT_DIR}"

