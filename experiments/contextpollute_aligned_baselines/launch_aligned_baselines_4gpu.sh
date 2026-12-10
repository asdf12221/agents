#!/usr/bin/env bash
# Paper-Aligned External Baselines 4-GPU Launcher (OOD600)
# Aligns exactly with SnapKV (NeurIPS'24), H2O (NeurIPS'23), PASTA (ICLR'24),
# and KVEraser official baselines (Delete-and-Shift, Instruction-Only Forgetting,
# Local Suffix Repair [Erase]).
#
# Usage:
#   GPU_IDS=0,1,2,3 bash launch_aligned_baselines_4gpu.sh qwen4b_ood
#   GPU_IDS=0,1,2,3 bash launch_aligned_baselines_4gpu.sh hermes8b_ood
#   GPU_IDS=0,1,2,3 bash launch_aligned_baselines_4gpu.sh llama8b_ood
#   GPU_IDS=0,1,2,3 bash launch_aligned_baselines_4gpu.sh all_ood

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-/home/jingyue/icml2027/.envs/commcp/bin/python}"
PHASE="${1:-qwen4b_ood}"
V3_DIR="${V3_DIR:-experiments/contextpollute_dual_gate_v3}"
REPO_ROOT="${REPO_ROOT:-third_party/Contextpollute}"

QWEN4B_MODEL="${QWEN4B_MODEL:-models/Qwen3-4B}"
HERMES8B_MODEL="${HERMES8B_MODEL:-models/Hermes-3-Llama-3.1-8B}"
LLAMA8B_MODEL="${LLAMA8B_MODEL:-/home/jingyue/icml2027/models/Llama-3.1-8B-Instruct}"
OOD_DATA="${OOD_DATA:-${REPO_ROOT}/data/test_ood_600.jsonl}"
GPU_IDS="${GPU_IDS:-0,1,2,3}"

export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

IFS=',' read -r -a GPUS <<< "$GPU_IDS"
NUM_SHARDS="${#GPUS[@]}"

run_ood() {
  local MODEL="$1" TAG="$2" BUNDLE="$3" EXTRA_FLAGS="$4"
  local OUT_DIR="results/contextpollute_aligned_baselines_${TAG}"
  mkdir -p "$OUT_DIR"
  rm -f "${OUT_DIR}/ood600_aligned_shard"*.jsonl
  echo "=== [Paper-Aligned Baselines OOD600] ${TAG} | GPUs=${GPU_IDS} ==="
  for idx in "${!GPUS[@]}"; do
    # shellcheck disable=SC2086
    CUDA_VISIBLE_DEVICES="${GPUS[$idx]}" "$PYTHON" -u "${SCRIPT_DIR}/run_aligned_ood600_eval.py" \
      --data "$OOD_DATA" --model "$MODEL" --bundle "$BUNDLE" --v3-dir "$V3_DIR" --repo-root "$REPO_ROOT" \
      --max-length 0 --num-shards "$NUM_SHARDS" --shard-idx "$idx" $EXTRA_FLAGS \
      --out "${OUT_DIR}/ood600_aligned_shard${idx}.jsonl" &
  done
  wait
  cat "${OUT_DIR}/ood600_aligned_shard"*.jsonl > "${OUT_DIR}/ood600_aligned.jsonl"
  "$PYTHON" -u "${SCRIPT_DIR}/run_aligned_ood600_eval.py" \
    --model "$MODEL" --v3-dir "$V3_DIR" --summarize-only \
    --out "${OUT_DIR}/ood600_aligned.jsonl" | tee "${OUT_DIR}/ood600_aligned.summary.txt"
}

case "$PHASE" in
  qwen4b_ood)
    run_ood "$QWEN4B_MODEL" "qwen4b" "results/contextpollute_v4_qwen4b/v4_method_bundle.pt" ""
    ;;
  hermes8b_ood)
    run_ood "$HERMES8B_MODEL" "hermes3_8b" "results/contextpollute_v4_hermes3_8b/v4_method_bundle.pt" ""
    ;;
  llama8b_ood)
    run_ood "$LLAMA8B_MODEL" "llama31_8b" "results/contextpollute_v4_llama31_8b/v4_method_bundle.pt" "--uniform-heads"
    ;;
  all_ood)
    run_ood "$QWEN4B_MODEL" "qwen4b" "results/contextpollute_v4_qwen4b/v4_method_bundle.pt" ""
    run_ood "$HERMES8B_MODEL" "hermes3_8b" "results/contextpollute_v4_hermes3_8b/v4_method_bundle.pt" ""
    run_ood "$LLAMA8B_MODEL" "llama31_8b" "results/contextpollute_v4_llama31_8b/v4_method_bundle.pt" "--uniform-heads"
    ;;
  *)
    echo "Unknown phase: $PHASE (use qwen4b_ood | hermes8b_ood | llama8b_ood | all_ood)"
    exit 1
    ;;
esac
