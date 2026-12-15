#!/usr/bin/env bash
set -euo pipefail

TAG="${1:-qwen8b}"
PYTHON="${PYTHON:-/home/jingyue/icml2027/.envs/commcp/bin/python}"
GPU_ID="${GPU_ID:-4}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4

case "$TAG" in
  qwen8b)     MODEL_PATH="models/Qwen3-8B" ;;
  qwen4b)     MODEL_PATH="models/Qwen3-4B" ;;
  hermes3_8b) MODEL_PATH="models/Hermes-3-Llama-3.1-8B" ;;
  qwen1_7b)   MODEL_PATH="models/Qwen3-1.7B" ;;
  llama31_8b) MODEL_PATH="/home/jingyue/icml2027/models/Llama-3.1-8B-Instruct" ;;
  *)
    echo "[ERROR] Unknown tag: $TAG (supported: qwen8b, qwen4b, hermes3_8b, qwen1_7b, llama31_8b)"
    exit 1
    ;;
esac

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="third_party/Contextpollute"
TRAIN_DATA="${REPO_ROOT}/data/val.jsonl"
TEST_DATA="${REPO_ROOT}/data/test_ood_600.jsonl"
OUT_DIR="results/detector_v3_master_ablation_${TAG}"
mkdir -p "$OUT_DIR"

CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON" -u "${SCRIPT_DIR}/run_master_ablation.py" \
  --train-data "$TRAIN_DATA" \
  --test-data "$TEST_DATA" \
  --backend hf_attn_dynamics \
  --model "$MODEL_PATH" \
  --feature-cache "${OUT_DIR}/v3_features_cache_${TAG}.npz" \
  --out-json "${OUT_DIR}/master_ablation_ood600.json" \
  --max-length 16384 \
  --epochs 140 \
  2>&1 | tee "${OUT_DIR}/master_ablation_ood600.log"
