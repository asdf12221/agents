#!/usr/bin/env bash
set -euo pipefail

# P0 Cache Suite: Runs Modules R, A (A0-A11), B (B1-B10), C (Compute/Scoring/Latency),
# D (Strict Conformal Deployment), and F2 (Minimal-Pair Anti-Shortcut) across all 5 cached models.
PYTHON="${PYTHON:-python3}"
GPU_ID="${GPU_ID:-0}"
SEEDS="${SEEDS:-42,43,44}"
EPOCHS="${EPOCHS:-120}"
OUT_ROOT="${OUT_ROOT:-results/icml_v2_cache}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4

MODELS=("qwen8b" "qwen4b" "hermes3_8b" "qwen1_7b" "llama31_8b")
if [ "$#" -gt 0 ]; then
  MODELS=("$@")
fi

mkdir -p "${OUT_ROOT}"

for TAG in "${MODELS[@]}"; do
  CACHE="results/detector_v3_master_ablation_${TAG}/v3_features_cache_${TAG}.npz"
  if [ ! -f "${CACHE}" ]; then
    echo "[ERROR] Missing cache for ${TAG}: ${CACHE}"
    exit 1
  fi
  OUT_DIR="${OUT_ROOT}/${TAG}"
  mkdir "${OUT_DIR}"
  echo "============================================================"
  echo "[P0 Cache Suite] Model=${TAG} | GPU=${GPU_ID} | Seeds=${SEEDS}"
  echo "============================================================"

  # 1) Module A (A0-A11) + Module D (Conformal) on canonical 36d
  "${PYTHON}" "${SCRIPT_DIR}/exp_a_baselines.py" \
    --cache "${CACHE}" \
    --out_dir "${OUT_DIR}" \
    --feature_mode 36d \
    --seeds "${SEEDS}" \
    --epochs "${EPOCHS}" \
    2>&1 | tee "${OUT_DIR}/module_a_36d.log"

  # 2) Module B (B1-B10) + Module C (Scoring/RK4/Dims/Factorization/Online Latency)
  "${PYTHON}" "${SCRIPT_DIR}/exp_bc_mechanisms.py" \
    --cache "${CACHE}" \
    --out_dir "${OUT_DIR}" \
    --seeds "${SEEDS}" \
    --epochs "${EPOCHS}" \
    2>&1 | tee "${OUT_DIR}/module_bc.log"

  # 3) Module F2 (Minimal-Pair Anti-Shortcut) + Module G1/G2 (Benchmark + Inverse RoPE Precision)
  "${PYTHON}" "${SCRIPT_DIR}/exp_fg_generalization_recovery.py" \
    --cache "${CACHE}" \
    --out_dir "${OUT_DIR}" \
    --epochs "${EPOCHS}" \
    2>&1 | tee "${OUT_DIR}/module_fg.log"
done

echo "[DONE] P0 Cache Suite finished -> ${OUT_ROOT}"

