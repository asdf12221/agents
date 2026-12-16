#!/usr/bin/env bash
set -euo pipefail

TAG="${1:-qwen8b}"
PYTHON="${PYTHON:-/home/jingyue/icml2027/.envs/commcp/bin/python}"
GPU_ID="${GPU_ID:-4}"
EPOCHS="${EPOCHS:-140}"
N_STEPS="${N_STEPS:-8}"
export OMP_NUM_THREADS=4

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CACHE_PATH="results/detector_v3_master_ablation_${TAG}/v3_features_cache_${TAG}.npz"
if [[ ! -f "$CACHE_PATH" ]]; then
  echo "[ERROR] Cached v3 features not found: $CACHE_PATH"
  echo "        Run detector_v3_master_ablation first (or pass CACHE_PATH=...)."
  exit 1
fi

OUT_DIR="results/histoflow_v4_ablation_${TAG}"
mkdir -p "$OUT_DIR"

CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON" -u "${SCRIPT_DIR}/run_v4_ablation.py" \
  --feature-cache "$CACHE_PATH" \
  --out-json "${OUT_DIR}/v4_ablation_ood600.json" \
  --epochs "$EPOCHS" \
  --n-steps "$N_STEPS" \
  2>&1 | tee "${OUT_DIR}/v4_ablation_ood600.log"
