#!/usr/bin/env bash
# v4 Method Upgrades Launcher on node01 (4x RTX 4090)
#   - Two-Layer Fusion ([mean+last]) ReceiptGate (F1 91.15% on Qwen3-4B OOD600)
#   - Innovation 1: Bipolar Soft-V (suppress polluted + boost clean evidence)
#   - Innovation 2: Head-Calibrated Soft-V (per-KV-head selectivity g_{l,h})
#   - Innovation 3: Subspace-Projected Soft-V (low-rank SVD orthogonal erasure)
#   - Combo       : Bipolar + Head-Calibrated Soft-V
#
# Usage:
#   # Quickest high-impact test (~15 min: fit v4 bundle + Qwen3-4B OOD600):
#   bash launch_v4_methods_4gpu.sh qwen4b_fast
#
#   # Full Qwen3-4B suite (~33 min: fit + OOD600 + strict 5-fold OOF val1121):
#   bash launch_v4_methods_4gpu.sh qwen4b
#
#   # Full Llama-3.1-8B suite (~40 min):
#   bash launch_v4_methods_4gpu.sh llama8b

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-/home/jingyue/icml2027/.envs/commcp/bin/python}"
PHASE="${1:-qwen4b_fast}"
V3_DIR="${V3_DIR:-experiments/contextpollute_dual_gate_v3}"
REPO_ROOT="${REPO_ROOT:-third_party/Contextpollute}"
VAL_JSONL="${REPO_ROOT}/data/val.jsonl"
OOD_JSONL="${REPO_ROOT}/data/test_ood_600.jsonl"

QWEN4B_MODEL="${QWEN4B_MODEL:-models/Qwen3-4B}"
LLAMA8B_MODEL="${LLAMA8B_MODEL:-/home/jingyue/icml2027/models/Llama-3.1-8B-Instruct}"
GPU_IDS="${GPU_IDS:-1,3}"

export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

IFS=',' read -r -a GPUS <<< "$GPU_IDS"
NUM_SHARDS="${#GPUS[@]}"

fit_model() {
  local MODEL="$1" TAG="$2" DEC_L="$3" RCPT_LS="$4"
  local OUT_DIR="results/contextpollute_v4_${TAG}"
  mkdir -p "$OUT_DIR"
  echo "=== [Fit v4] ${TAG} (dec=L${DEC_L}, rcpt=L${RCPT_LS}) ==="
  CUDA_VISIBLE_DEVICES="${GPUS[0]}" "$PYTHON" -u "${SCRIPT_DIR}/fit_v4_method_artifacts.py" \
    --val "$VAL_JSONL" --model "$MODEL" --v3-dir "$V3_DIR" \
    --dec-layer "$DEC_L" --rcpt-layers "$RCPT_LS" --subspace-rank 8 \
    --max-kv-calib-samples 400 --max-length 16384 \
    --out "${OUT_DIR}/v4_method_bundle.pt"
}

eval_model_split() {
  local MODEL="$1" TAG="$2" SPLIT_NAME="$3" DATA_PATH="$4" EXTRA_FLAGS="$5"
  local OUT_DIR="results/contextpollute_v4_${TAG}"
  local BUNDLE="${OUT_DIR}/v4_method_bundle.pt"
  mkdir -p "$OUT_DIR"
  echo "=== [Eval v4] ${TAG} on ${SPLIT_NAME} ==="
  for idx in "${!GPUS[@]}"; do
    CUDA_VISIBLE_DEVICES="${GPUS[$idx]}" "$PYTHON" -u "${SCRIPT_DIR}/run_v4_methods_eval.py" \
      --data "$DATA_PATH" --model "$MODEL" --v4-bundle "$BUNDLE" \
      --v3-dir "$V3_DIR" --repo-root "$REPO_ROOT" \
      $EXTRA_FLAGS \
      --max-length 0 --num-shards "$NUM_SHARDS" --shard-idx "$idx" \
      --out "${OUT_DIR}/${SPLIT_NAME}_shard${idx}.jsonl" &
  done
  wait
  cat "${OUT_DIR}/${SPLIT_NAME}"_shard*.jsonl > "${OUT_DIR}/${SPLIT_NAME}.jsonl"
  "$PYTHON" -u "${SCRIPT_DIR}/run_v4_methods_eval.py" \
    --data "$DATA_PATH" --model "$MODEL" --v3-dir "$V3_DIR" --repo-root "$REPO_ROOT" \
    --summarize-only --out "${OUT_DIR}/${SPLIT_NAME}.jsonl" | tee "${OUT_DIR}/${SPLIT_NAME}.summary.txt"
}

case "$PHASE" in
  qwen4b_fit)
    fit_model "$QWEN4B_MODEL" "qwen4b" 24 "16,20"
    ;;
  qwen4b_ood)
    eval_model_split "$QWEN4B_MODEL" "qwen4b" "ood600_v4" "$OOD_JSONL" "--receipt-threshold 0.55 --margin-over-median 0.08 --max-masked-units 0"
    ;;
  qwen4b_val)
    eval_model_split "$QWEN4B_MODEL" "qwen4b" "val1121_v4_oof" "$VAL_JSONL" "--use-oof --receipt-threshold 0.50 --margin-over-median 0.0 --max-masked-units 0"
    ;;
  qwen4b_fast)
    fit_model "$QWEN4B_MODEL" "qwen4b" 24 "16,20"
    eval_model_split "$QWEN4B_MODEL" "qwen4b" "ood600_v4" "$OOD_JSONL" "--receipt-threshold 0.55 --margin-over-median 0.08 --max-masked-units 0"
    ;;
  qwen4b)
    fit_model "$QWEN4B_MODEL" "qwen4b" 24 "16,20"
    eval_model_split "$QWEN4B_MODEL" "qwen4b" "ood600_v4" "$OOD_JSONL" "--receipt-threshold 0.55 --margin-over-median 0.08 --max-masked-units 0"
    eval_model_split "$QWEN4B_MODEL" "qwen4b" "val1121_v4_oof" "$VAL_JSONL" "--use-oof --receipt-threshold 0.50 --margin-over-median 0.0 --max-masked-units 0"
    ;;
  llama8b)
    fit_model "$LLAMA8B_MODEL" "llama31_8b" 21 "11,14"
    eval_model_split "$LLAMA8B_MODEL" "llama31_8b" "ood600_v4" "$OOD_JSONL" "--receipt-threshold 0.55 --margin-over-median 0.08 --max-masked-units 0"
    eval_model_split "$LLAMA8B_MODEL" "llama31_8b" "val1121_v4_oof" "$VAL_JSONL" "--use-oof --receipt-threshold 0.50 --margin-over-median 0.0 --max-masked-units 0"
    ;;
  *)
    echo "Unknown phase: $PHASE (use qwen4b_fast | qwen4b | qwen4b_fit | qwen4b_ood | qwen4b_val | llama8b)"
    exit 1
    ;;
esac
