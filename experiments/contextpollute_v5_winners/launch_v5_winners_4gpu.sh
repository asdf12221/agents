#!/usr/bin/env bash
# v5 Winners Final Closure Launcher (4x RTX 4090, ZERO extra Stage 0 fitting!)
# Directly reuses existing results/contextpollute_v4_{qwen4b,llama31_8b}/v4_method_bundle.pt
#
# Usage:
#   # Run ALL 3 closure splits sequentially (~25 min on 4 GPUs):
#   GPU_IDS=0,1,2,3 bash launch_v5_winners_4gpu.sh all_final
#
#   # Or run individually:
#   GPU_IDS=0,1,2,3 bash launch_v5_winners_4gpu.sh qwen4b_val
#   GPU_IDS=0,1,2,3 bash launch_v5_winners_4gpu.sh llama8b_ood
#   GPU_IDS=0,1,2,3 bash launch_v5_winners_4gpu.sh llama8b_val

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-/home/jingyue/icml2027/.envs/commcp/bin/python}"
PHASE="${1:-all_final}"
V3_DIR="${V3_DIR:-experiments/contextpollute_dual_gate_v3}"
REPO_ROOT="${REPO_ROOT:-third_party/Contextpollute}"
VAL_JSONL="${REPO_ROOT}/data/val.jsonl"
OOD_JSONL="${REPO_ROOT}/data/test_ood_600.jsonl"

QWEN4B_MODEL="${QWEN4B_MODEL:-models/Qwen3-4B}"
LLAMA8B_MODEL="${LLAMA8B_MODEL:-/home/jingyue/icml2027/models/Llama-3.1-8B-Instruct}"
GPU_IDS="${GPU_IDS:-0,1,2,3}"

export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

IFS=',' read -r -a GPUS <<< "$GPU_IDS"
NUM_SHARDS="${#GPUS[@]}"

run_split() {
  local MODEL="$1" TAG="$2" BUNDLE="$3" SPLIT_NAME="$4" DATA_PATH="$5" EXTRA_FLAGS="$6"
  local OUT_DIR="results/contextpollute_v5_winners_${TAG}"
  mkdir -p "$OUT_DIR"
  rm -f "${OUT_DIR}/${SPLIT_NAME}"_shard*.jsonl
  echo "=== [v5 Winners] ${TAG} | ${SPLIT_NAME} | GPUs=${GPU_IDS} ==="
  for idx in "${!GPUS[@]}"; do
    CUDA_VISIBLE_DEVICES="${GPUS[$idx]}" "$PYTHON" -u "${SCRIPT_DIR}/run_v5_winners_eval.py" \
      --data "$DATA_PATH" --model "$MODEL" --bundle "$BUNDLE" \
      --v3-dir "$V3_DIR" --repo-root "$REPO_ROOT" \
      $EXTRA_FLAGS \
      --max-length 0 --num-shards "$NUM_SHARDS" --shard-idx "$idx" \
      --out "${OUT_DIR}/${SPLIT_NAME}_shard${idx}.jsonl" &
  done
  wait
  cat "${OUT_DIR}/${SPLIT_NAME}"_shard*.jsonl > "${OUT_DIR}/${SPLIT_NAME}.jsonl"
  "$PYTHON" -u "${SCRIPT_DIR}/run_v5_winners_eval.py" \
    --data "$DATA_PATH" --model "$MODEL" --v3-dir "$V3_DIR" --repo-root "$REPO_ROOT" \
    --summarize-only --out "${OUT_DIR}/${SPLIT_NAME}.jsonl" | tee "${OUT_DIR}/${SPLIT_NAME}.summary.txt"
}

case "$PHASE" in
  qwen4b_ood)
    run_split "$QWEN4B_MODEL" "qwen4b" "results/contextpollute_v4_qwen4b/v4_method_bundle.pt" \
      "ood600_winners" "$OOD_JSONL" "--receipt-threshold 0.55 --margin-over-median 0.08 --max-masked-units 0"
    ;;
  qwen4b_val)
    run_split "$QWEN4B_MODEL" "qwen4b" "results/contextpollute_v4_qwen4b/v4_method_bundle.pt" \
      "val1121_winners_oof" "$VAL_JSONL" "--use-oof --receipt-threshold 0.50 --margin-over-median 0.0 --max-masked-units 0"
    ;;
  llama8b_ood)
    run_split "$LLAMA8B_MODEL" "llama31_8b" "results/contextpollute_v4_llama31_8b/v4_method_bundle.pt" \
      "ood600_winners" "$OOD_JSONL" "--receipt-threshold 0.55 --margin-over-median 0.08 --max-masked-units 0"
    ;;
  llama8b_val)
    run_split "$LLAMA8B_MODEL" "llama31_8b" "results/contextpollute_v4_llama31_8b/v4_method_bundle.pt" \
      "val1121_winners_oof" "$VAL_JSONL" "--use-oof --receipt-threshold 0.50 --margin-over-median 0.0 --max-masked-units 0"
    ;;
  all_final)
    run_split "$QWEN4B_MODEL" "qwen4b" "results/contextpollute_v4_qwen4b/v4_method_bundle.pt" \
      "ood600_winners" "$OOD_JSONL" "--receipt-threshold 0.55 --margin-over-median 0.08 --max-masked-units 0"
    run_split "$QWEN4B_MODEL" "qwen4b" "results/contextpollute_v4_qwen4b/v4_method_bundle.pt" \
      "val1121_winners_oof" "$VAL_JSONL" "--use-oof --receipt-threshold 0.50 --margin-over-median 0.0 --max-masked-units 0"
    run_split "$LLAMA8B_MODEL" "llama31_8b" "results/contextpollute_v4_llama31_8b/v4_method_bundle.pt" \
      "ood600_winners" "$OOD_JSONL" "--receipt-threshold 0.55 --margin-over-median 0.08 --max-masked-units 0"
    run_split "$LLAMA8B_MODEL" "llama31_8b" "results/contextpollute_v4_llama31_8b/v4_method_bundle.pt" \
      "val1121_winners_oof" "$VAL_JSONL" "--use-oof --receipt-threshold 0.50 --margin-over-median 0.0 --max-masked-units 0"
    ;;
  *)
    echo "Unknown phase: $PHASE (use qwen4b_ood | qwen4b_val | llama8b_ood | llama8b_val | all_final)"
    exit 1
    ;;
esac
