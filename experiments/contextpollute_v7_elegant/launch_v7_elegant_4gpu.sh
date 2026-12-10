#!/usr/bin/env bash
# ContextPollute v7 First-Principles Elegant Suite Launcher (4-GPU Sharded)
# Reuses existing v4_method_bundle.pt for all 12 runtime arms (D1, D2, D4–D11),
# plus standalone D3 Listwise Low-Rank Bilinear Gate training & OOF/OOD benchmark.
#
# Usage:
#   GPU_IDS=0,1,2,3 bash launch_v7_elegant_4gpu.sh qwen4b_ood
#   GPU_IDS=0,1,2,3 bash launch_v7_elegant_4gpu.sh llama8b_ood
#   GPU_IDS=0,1,2,3 bash launch_v7_elegant_4gpu.sh all_ood
#   GPU_IDS=0 bash launch_v7_elegant_4gpu.sh d3_gate_qwen4b
#   GPU_IDS=0 bash launch_v7_elegant_4gpu.sh d3_gate_llama8b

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
ARMS="${ARMS:-all}"

export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

IFS=',' read -r -a GPUS <<< "$GPU_IDS"
NUM_SHARDS="${#GPUS[@]}"

run_split() {
  local MODEL="$1" TAG="$2" BUNDLE="$3" DATA="$4" SPLIT="$5" EXTRA_FLAGS="$6"
  local OUT_DIR="results/contextpollute_v7_elegant_${TAG}"
  mkdir -p "$OUT_DIR"
  rm -f "${OUT_DIR}/${SPLIT}_v7_shard"*.jsonl
  echo "=== [v7 Elegant Suite] ${TAG} | ${SPLIT} | GPUs=${GPU_IDS} | ARMS=${ARMS} ==="
  for idx in "${!GPUS[@]}"; do
    # shellcheck disable=SC2086
    CUDA_VISIBLE_DEVICES="${GPUS[$idx]}" "$PYTHON" -u "${SCRIPT_DIR}/run_v7_elegant_eval.py" \
      --data "$DATA" --model "$MODEL" --bundle "$BUNDLE" --v3-dir "$V3_DIR" --repo-root "$REPO_ROOT" \
      --arms "$ARMS" --max-length 0 --num-shards "$NUM_SHARDS" --shard-idx "$idx" $EXTRA_FLAGS \
      --out "${OUT_DIR}/${SPLIT}_v7_shard${idx}.jsonl" &
  done
  wait
  cat "${OUT_DIR}/${SPLIT}_v7_shard"*.jsonl > "${OUT_DIR}/${SPLIT}_v7.jsonl"
  "$PYTHON" -u "${SCRIPT_DIR}/run_v7_elegant_eval.py" \
    --model "$MODEL" --v3-dir "$V3_DIR" --summarize-only \
    --out "${OUT_DIR}/${SPLIT}_v7.jsonl" | tee "${OUT_DIR}/${SPLIT}_v7.summary.txt"
}

run_d3_gate() {
  local MODEL="$1" TAG="$2" LAYERS="$3"
  local OUT_DIR="results/contextpollute_v7_elegant_${TAG}"
  mkdir -p "$OUT_DIR"
  echo "=== [v7 D3 Listwise Low-Rank Bilinear Gate] ${TAG} | Layers=${LAYERS} ==="
  CUDA_VISIBLE_DEVICES="${GPUS[0]}" "$PYTHON" -u "${SCRIPT_DIR}/fit_d3_listwise_gate.py" \
    --val "$VAL_DATA" --ood "$OOD_DATA" --model "$MODEL" --rcpt-layers "$LAYERS" \
    --v3-dir "$V3_DIR" --rank 64 --epochs 12 \
    --out "${OUT_DIR}/d3_listwise_gate.pt" | tee "${OUT_DIR}/d3_listwise_gate.summary.txt"
}

case "$PHASE" in
  qwen4b_ood)
    run_split "$QWEN4B_MODEL" "qwen4b" "results/contextpollute_v4_qwen4b/v4_method_bundle.pt" "$OOD_DATA" "ood600" ""
    ;;
  llama8b_ood)
    run_split "$LLAMA8B_MODEL" "llama31_8b" "results/contextpollute_v4_llama31_8b/v4_method_bundle.pt" "$OOD_DATA" "ood600" "--uniform-heads"
    ;;
  hermes8b_ood)
    run_split "$HERMES8B_MODEL" "hermes3_8b" "results/contextpollute_v4_hermes3_8b/v4_method_bundle.pt" "$OOD_DATA" "ood600" ""
    ;;
  all_ood)
    run_split "$QWEN4B_MODEL" "qwen4b" "results/contextpollute_v4_qwen4b/v4_method_bundle.pt" "$OOD_DATA" "ood600" ""
    run_split "$LLAMA8B_MODEL" "llama31_8b" "results/contextpollute_v4_llama31_8b/v4_method_bundle.pt" "$OOD_DATA" "ood600" "--uniform-heads"
    ;;
  d3_gate_qwen4b)
    run_d3_gate "$QWEN4B_MODEL" "qwen4b" "16,20"
    ;;
  d3_gate_llama8b)
    run_d3_gate "$LLAMA8B_MODEL" "llama31_8b" "11,14"
    ;;
  d3_gate_hermes8b)
    run_d3_gate "$HERMES8B_MODEL" "hermes3_8b" "11,14"
    ;;
  *)
    echo "Unknown phase: $PHASE (use qwen4b_ood | llama8b_ood | all_ood | d3_gate_qwen4b | d3_gate_llama8b)"
    exit 1
    ;;
esac
