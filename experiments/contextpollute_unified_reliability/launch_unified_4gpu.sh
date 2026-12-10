#!/usr/bin/env bash
# Posterior Reliability KV Scaling Launcher (4-GPU Sharded, Zero Retraining, Zero Calibration)
# Reuses existing v4_method_bundle.pt directly!
#
# Usage:
#   GPU_IDS=0,1,2,3 bash launch_unified_4gpu.sh all_ood
#   GPU_IDS=0,1,2,3 bash launch_unified_4gpu.sh qwen4b_ood
#   GPU_IDS=0,1,2,3 bash launch_unified_4gpu.sh llama8b_ood
#   GPU_IDS=0,1,2,3 bash launch_unified_4gpu.sh qwen4b_val
#   GPU_IDS=0,1,2,3 bash launch_unified_4gpu.sh llama8b_val

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-/home/jingyue/icml2027/.envs/commcp/bin/python}"
PHASE="${1:-all_ood}"
V3_DIR="${V3_DIR:-experiments/contextpollute_dual_gate_v3}"
REPO_ROOT="${REPO_ROOT:-third_party/Contextpollute}"

QWEN4B_MODEL="${QWEN4B_MODEL:-models/Qwen3-4B}"
LLAMA8B_MODEL="${LLAMA8B_MODEL:-/home/jingyue/icml2027/models/Llama-3.1-8B-Instruct}"
HERMES8B_MODEL="${HERMES8B_MODEL:-models/Hermes-3-Llama-3.1-8B}"
OOD_DATA="${OOD_DATA:-${REPO_ROOT}/data/test_ood_600.jsonl}"
VAL_DATA="${VAL_DATA:-${REPO_ROOT}/data/val.jsonl}"
GPU_IDS="${GPU_IDS:-0,1,2,3}"

export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

IFS=',' read -r -a GPUS <<< "$GPU_IDS"
NUM_SHARDS="${#GPUS[@]}"

run_split() {
  local MODEL="$1" TAG="$2" BUNDLE="$3" DATA="$4" SPLIT="$5" EXTRA_FLAGS="$6"
  local OUT_DIR="results/contextpollute_unified_${TAG}"
  mkdir -p "$OUT_DIR"
  rm -f "${OUT_DIR}/${SPLIT}_unified_shard"*.jsonl
  echo "=== [Posterior Reliability KV] ${TAG} | ${SPLIT} | GPUs=${GPU_IDS} ==="
  for idx in "${!GPUS[@]}"; do
    # shellcheck disable=SC2086
    CUDA_VISIBLE_DEVICES="${GPUS[$idx]}" "$PYTHON" -u "${SCRIPT_DIR}/run_unified_reliability_eval.py" \
      --data "$DATA" --model "$MODEL" --bundle "$BUNDLE" --v3-dir "$V3_DIR" --repo-root "$REPO_ROOT" \
      --max-length 0 --num-shards "$NUM_SHARDS" --shard-idx "$idx" $EXTRA_FLAGS \
      --out "${OUT_DIR}/${SPLIT}_unified_shard${idx}.jsonl" &
  done
  wait
  cat "${OUT_DIR}/${SPLIT}_unified_shard"*.jsonl > "${OUT_DIR}/${SPLIT}_unified.jsonl"
  "$PYTHON" -u "${SCRIPT_DIR}/run_unified_reliability_eval.py" \
    --model "$MODEL" --v3-dir "$V3_DIR" --summarize-only \
    --out "${OUT_DIR}/${SPLIT}_unified.jsonl" | tee "${OUT_DIR}/${SPLIT}_unified.summary.txt"
}

case "$PHASE" in
  qwen4b_ood)
    run_split "$QWEN4B_MODEL" "qwen4b" "results/contextpollute_v4_qwen4b/v4_method_bundle.pt" "$OOD_DATA" "ood600" ""
    ;;
  qwen4b_val)
    run_split "$QWEN4B_MODEL" "qwen4b" "results/contextpollute_v4_qwen4b/v4_method_bundle.pt" "$VAL_DATA" "val1121_oof" "--use-oof --receipt-threshold 0.50 --margin-over-median 0.0"
    ;;
  llama8b_ood)
    run_split "$LLAMA8B_MODEL" "llama31_8b" "results/contextpollute_v4_llama31_8b/v4_method_bundle.pt" "$OOD_DATA" "ood600" ""
    ;;
  llama8b_val)
    run_split "$LLAMA8B_MODEL" "llama31_8b" "results/contextpollute_v4_llama31_8b/v4_method_bundle.pt" "$VAL_DATA" "val1121_oof" "--use-oof --receipt-threshold 0.50 --margin-over-median 0.0"
    ;;
  hermes8b_ood)
    run_split "$HERMES8B_MODEL" "hermes3_8b" "results/contextpollute_v4_hermes3_8b/v4_method_bundle.pt" "$OOD_DATA" "ood600" ""
    ;;
  hermes8b_val)
    run_split "$HERMES8B_MODEL" "hermes3_8b" "results/contextpollute_v4_hermes3_8b/v4_method_bundle.pt" "$VAL_DATA" "val1121_oof" "--use-oof --receipt-threshold 0.50 --margin-over-median 0.0"
    ;;
  all_ood)
    run_split "$QWEN4B_MODEL" "qwen4b" "results/contextpollute_v4_qwen4b/v4_method_bundle.pt" "$OOD_DATA" "ood600" ""
    run_split "$LLAMA8B_MODEL" "llama31_8b" "results/contextpollute_v4_llama31_8b/v4_method_bundle.pt" "$OOD_DATA" "ood600" ""
    ;;
  *)
    echo "Unknown phase: $PHASE (use qwen4b_ood | llama8b_ood | qwen4b_val | llama8b_val | all_ood)"
    exit 1
    ;;
esac
