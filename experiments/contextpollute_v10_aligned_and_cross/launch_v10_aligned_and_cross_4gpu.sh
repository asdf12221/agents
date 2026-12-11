#!/usr/bin/env bash
# ContextPollute v10 Strictly-Aligned External Baselines (OOD-600) + Zero-Shot Cross-Dataset Transfer (BFCL V4 Hard)
#
# Reuses FROZEN ContextPollute `v4_method_bundle.pt` + `d3_listwise_gate.pt` across all 5 models.
# Automatically enables `--offload-base-kv` on 8B models to guarantee zero OOM on 24GB RTX 4090.
#
# Usage (4x RTX 4090):
#   # Track 1: Strictly-Aligned External Baselines on OOD-600 (Detector Parity = D3)
#   GPU_IDS=0,1,2,3 bash launch_v10_aligned_and_cross_4gpu.sh aligned_qwen4b
#   GPU_IDS=0,1,2,3 bash launch_v10_aligned_and_cross_4gpu.sh aligned_qwen8b
#   GPU_IDS=0,1,2,3 bash launch_v10_aligned_and_cross_4gpu.sh aligned_hermes8b
#   GPU_IDS=0,1,2,3 bash launch_v10_aligned_and_cross_4gpu.sh aligned_llama8b
#   GPU_IDS=0,1,2,3 bash launch_v10_aligned_and_cross_4gpu.sh all_aligned
#
#   # Track 2: Zero-Shot Cross-Dataset Hard Transfer on BFCL V4 (live_multiple + multiple)
#   GPU_IDS=0,1,2,3 bash launch_v10_aligned_and_cross_4gpu.sh bfcl_qwen4b
#   GPU_IDS=0,1,2,3 bash launch_v10_aligned_and_cross_4gpu.sh bfcl_qwen8b
#   GPU_IDS=0,1,2,3 bash launch_v10_aligned_and_cross_4gpu.sh bfcl_hermes8b
#   GPU_IDS=0,1,2,3 bash launch_v10_aligned_and_cross_4gpu.sh bfcl_llama8b
#   GPU_IDS=0,1,2,3 bash launch_v10_aligned_and_cross_4gpu.sh all_bfcl

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-/home/jingyue/icml2027/.envs/commcp/bin/python}"
PHASE="${1:-aligned_qwen4b}"

V3_DIR="${V3_DIR:-experiments/contextpollute_dual_gate_v3}"
ALIGNED_DIR="${ALIGNED_DIR:-experiments/contextpollute_aligned_baselines}"
CROSS_DIR="${CROSS_DIR:-experiments/contextpollute_cross_dataset_v2}"
V9_DIR="${V9_DIR:-experiments/contextpollute_v9_d3_rope}"
REPO_ROOT="${REPO_ROOT:-third_party/Contextpollute}"

QWEN17B_MODEL="${QWEN17B_MODEL:-models/Qwen3-1.7B}"
QWEN4B_MODEL="${QWEN4B_MODEL:-models/Qwen3-4B}"
QWEN8B_MODEL="${QWEN8B_MODEL:-models/Qwen3-8B}"
HERMES8B_MODEL="${HERMES8B_MODEL:-models/Hermes-3-Llama-3.1-8B}"
LLAMA8B_MODEL="${LLAMA8B_MODEL:-/home/jingyue/icml2027/models/Llama-3.1-8B-Instruct}"

OOD_DATA="${OOD_DATA:-${REPO_ROOT}/data/test_ood_600.jsonl}"
BFCL_SUBSETS="${BFCL_SUBSETS:-live_multiple,multiple}"
GPU_IDS="${GPU_IDS:-0,1,2,3}"
ARMS="${ARMS:-all}"

export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

IFS=',' read -r -a GPUS <<< "$GPU_IDS"
NUM_SHARDS="${#GPUS[@]}"

run_aligned() {
  local MODEL="$1" TAG="$2" EXTRA_FLAGS="$3"
  local BUNDLE="results/contextpollute_v4_${TAG}/v4_method_bundle.pt"
  local D3_CKPT="results/contextpollute_v7_elegant_${TAG}/d3_listwise_gate.pt"
  local OUT_DIR="results/contextpollute_v10_aligned_${TAG}"
  mkdir -p "$OUT_DIR"
  rm -f "${OUT_DIR}/ood600_v10_aligned_shard"*.jsonl
  echo "=== [Track 1: v10 Strictly-Aligned Baselines OOD-600] ${TAG} | GPUs=${GPU_IDS} | ARMS=${ARMS} ==="
  for idx in "${!GPUS[@]}"; do
    # shellcheck disable=SC2086
    CUDA_VISIBLE_DEVICES="${GPUS[$idx]}" "$PYTHON" -u "${SCRIPT_DIR}/run_v10_aligned_ood600.py" \
      --data "$OOD_DATA" --model "$MODEL" --bundle "$BUNDLE" --d3-ckpt "$D3_CKPT" \
      --v3-dir "$V3_DIR" --aligned-dir "$ALIGNED_DIR" --v9-dir "$V9_DIR" --repo-root "$REPO_ROOT" \
      --arms "$ARMS" --max-length 0 --num-shards "$NUM_SHARDS" --shard-idx "$idx" $EXTRA_FLAGS \
      --out "${OUT_DIR}/ood600_v10_aligned_shard${idx}.jsonl" &
  done
  wait
  cat "${OUT_DIR}/ood600_v10_aligned_shard"*.jsonl > "${OUT_DIR}/ood600_v10_aligned.jsonl"
  "$PYTHON" -u "${SCRIPT_DIR}/run_v10_aligned_ood600.py" \
    --model "$MODEL" --summarize-only \
    --out "${OUT_DIR}/ood600_v10_aligned.jsonl" | tee "${OUT_DIR}/ood600_v10_aligned.summary.txt"
}

run_bfcl() {
  local MODEL="$1" TAG="$2" EXTRA_FLAGS="$3"
  local BUNDLE="results/contextpollute_v4_${TAG}/v4_method_bundle.pt"
  local D3_CKPT="results/contextpollute_v7_elegant_${TAG}/d3_listwise_gate.pt"
  local OUT_DIR="results/contextpollute_v10_bfcl_hard_${TAG}"
  mkdir -p "$OUT_DIR"
  rm -f "${OUT_DIR}/bfcl_v10_shard"*.jsonl
  echo "=== [Track 2: v10 Zero-Shot BFCL V4 Hard Transfer] ${TAG} | GPUs=${GPU_IDS} | ARMS=${ARMS} ==="
  "$PYTHON" -u -c "import sys; sys.path.insert(0, '${CROSS_DIR}'); from pathlib import Path; from run_bfcl_hard_transfer import ensure_bfcl_files; ensure_bfcl_files(Path('data/bfcl_v4'), [s.strip() for s in '${BFCL_SUBSETS}'.split(',') if s.strip()])"
  for idx in "${!GPUS[@]}"; do
    # shellcheck disable=SC2086
    CUDA_VISIBLE_DEVICES="${GPUS[$idx]}" "$PYTHON" -u "${SCRIPT_DIR}/run_v10_bfcl_hard_transfer.py" \
      --bfcl-dir data/bfcl_v4 --subsets "$BFCL_SUBSETS" \
      --model "$MODEL" --bundle "$BUNDLE" --d3-ckpt "$D3_CKPT" \
      --v3-dir "$V3_DIR" --aligned-dir "$ALIGNED_DIR" --cross-dir "$CROSS_DIR" --v9-dir "$V9_DIR" \
      --arms "$ARMS" --n-distractors 2 --max-samples-per-subset 200 \
      --num-shards "$NUM_SHARDS" --shard-idx "$idx" $EXTRA_FLAGS \
      --out "${OUT_DIR}/bfcl_v10_shard${idx}.jsonl" &
  done
  wait
  cat "${OUT_DIR}/bfcl_v10_shard"*.jsonl > "${OUT_DIR}/bfcl_v10.jsonl"
  "$PYTHON" -u "${SCRIPT_DIR}/run_v10_bfcl_hard_transfer.py" \
    --model "$MODEL" --summarize-only \
    --out "${OUT_DIR}/bfcl_v10.jsonl" | tee "${OUT_DIR}/bfcl_v10.summary.txt"
}

case "$PHASE" in
  aligned_qwen17b) run_aligned "$QWEN17B_MODEL" "qwen1.7b" "" ;;
  aligned_qwen4b)  run_aligned "$QWEN4B_MODEL"  "qwen4b"   "" ;;
  aligned_qwen8b)  run_aligned "$QWEN8B_MODEL"  "qwen8b"   "--offload-base-kv" ;;
  aligned_hermes8b) run_aligned "$HERMES8B_MODEL" "hermes3_8b" "--offload-base-kv" ;;
  aligned_llama8b) run_aligned "$LLAMA8B_MODEL" "llama31_8b" "--offload-base-kv" ;;
  all_aligned)
    run_aligned "$QWEN4B_MODEL"   "qwen4b"     ""
    run_aligned "$QWEN8B_MODEL"   "qwen8b"     "--offload-base-kv"
    run_aligned "$HERMES8B_MODEL" "hermes3_8b" "--offload-base-kv"
    run_aligned "$LLAMA8B_MODEL"  "llama31_8b" "--offload-base-kv"
    ;;

  bfcl_qwen17b)  run_bfcl "$QWEN17B_MODEL" "qwen1.7b" "" ;;
  bfcl_qwen4b)   run_bfcl "$QWEN4B_MODEL"  "qwen4b"   "" ;;
  bfcl_qwen8b)   run_bfcl "$QWEN8B_MODEL"  "qwen8b"   "--offload-base-kv" ;;
  bfcl_hermes8b) run_bfcl "$HERMES8B_MODEL" "hermes3_8b" "--offload-base-kv" ;;
  bfcl_llama8b)  run_bfcl "$LLAMA8B_MODEL" "llama31_8b" "--offload-base-kv" ;;
  all_bfcl)
    run_bfcl "$QWEN4B_MODEL"   "qwen4b"     ""
    run_bfcl "$QWEN8B_MODEL"   "qwen8b"     "--offload-base-kv"
    run_bfcl "$HERMES8B_MODEL" "hermes3_8b" "--offload-base-kv"
    run_bfcl "$LLAMA8B_MODEL"  "llama31_8b" "--offload-base-kv"
    ;;

  *)
    echo "Unknown phase: $PHASE"
    echo "Track 1 (OOD-600 External Baselines): aligned_qwen17b | aligned_qwen4b | aligned_qwen8b | aligned_hermes8b | aligned_llama8b | all_aligned"
    echo "Track 2 (BFCL V4 Zero-Shot Transfer): bfcl_qwen17b    | bfcl_qwen4b    | bfcl_qwen8b    | bfcl_hermes8b    | bfcl_llama8b    | all_bfcl"
    exit 1
    ;;
esac
