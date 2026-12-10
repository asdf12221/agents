#!/usr/bin/env bash
# Cross-Dataset Hard Transfer (BFCL V4) + External Baselines (OOD600) 4-GPU Launcher
# Reuses FROZEN ContextPollute v4_method_bundle.pt (ZERO retraining!)
#
# Usage:
#   # Track 1: BFCL V4 Hard Multi-Turn Cross-Dataset Transfer + Baselines (4 GPUs)
#   GPU_IDS=0,1,2,3 bash launch_cross_dataset_v2_4gpu.sh bfcl_qwen4b
#   GPU_IDS=0,1,2,3 bash launch_cross_dataset_v2_4gpu.sh bfcl_hermes8b
#   GPU_IDS=0,1,2,3 bash launch_cross_dataset_v2_4gpu.sh bfcl_llama8b
#
#   # Track 2: ContextPollute OOD600 Head-to-Head External Baselines (4 GPUs)
#   GPU_IDS=0,1,2,3 bash launch_cross_dataset_v2_4gpu.sh ood_baselines_qwen4b
#   GPU_IDS=0,1,2,3 bash launch_cross_dataset_v2_4gpu.sh ood_baselines_hermes8b
#   GPU_IDS=0,1,2,3 bash launch_cross_dataset_v2_4gpu.sh ood_baselines_llama8b

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-/home/jingyue/icml2027/.envs/commcp/bin/python}"
PHASE="${1:-bfcl_qwen4b}"
V3_DIR="${V3_DIR:-experiments/contextpollute_dual_gate_v3}"
REPO_ROOT="${REPO_ROOT:-third_party/Contextpollute}"

QWEN4B_MODEL="${QWEN4B_MODEL:-models/Qwen3-4B}"
HERMES8B_MODEL="${HERMES8B_MODEL:-models/Hermes-3-Llama-3.1-8B}"
LLAMA8B_MODEL="${LLAMA8B_MODEL:-/home/jingyue/icml2027/models/Llama-3.1-8B-Instruct}"
OOD_DATA="${OOD_DATA:-${REPO_ROOT}/data/test_ood_600.jsonl}"
BFCL_SUBSETS="${BFCL_SUBSETS:-live_multiple,multiple}"
GPU_IDS="${GPU_IDS:-0,1,2,3}"

export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

IFS=',' read -r -a GPUS <<< "$GPU_IDS"
NUM_SHARDS="${#GPUS[@]}"

run_bfcl_hard() {
  local MODEL="$1" TAG="$2" BUNDLE="$3" EXTRA_FLAGS="$4"
  local OUT_DIR="results/contextpollute_bfcl_hard_${TAG}"
  mkdir -p "$OUT_DIR"
  rm -f "${OUT_DIR}/bfcl_hard_shard"*.jsonl
  echo "=== [Track 1: BFCL V4 Hard Multi-Turn Transfer + Baselines] ${TAG} | GPUs=${GPU_IDS} ==="
  "$PYTHON" -u -c "import sys; sys.path.insert(0, '${SCRIPT_DIR}'); from pathlib import Path; from run_bfcl_hard_transfer import ensure_bfcl_files; ensure_bfcl_files(Path('data/bfcl_v4'), [s.strip() for s in '${BFCL_SUBSETS}'.split(',') if s.strip()])"
  for idx in "${!GPUS[@]}"; do
    # shellcheck disable=SC2086
    CUDA_VISIBLE_DEVICES="${GPUS[$idx]}" "$PYTHON" -u "${SCRIPT_DIR}/run_bfcl_hard_transfer.py" \
      --bfcl-dir data/bfcl_v4 --subsets "$BFCL_SUBSETS" \
      --model "$MODEL" --bundle "$BUNDLE" --v3-dir "$V3_DIR" \
      --n-distractors 2 --max-samples-per-subset 200 --num-shards "$NUM_SHARDS" --shard-idx "$idx" $EXTRA_FLAGS \
      --out "${OUT_DIR}/bfcl_hard_shard${idx}.jsonl" &
  done
  wait
  cat "${OUT_DIR}/bfcl_hard_shard"*.jsonl > "${OUT_DIR}/bfcl_hard.jsonl"
  "$PYTHON" -u "${SCRIPT_DIR}/run_bfcl_hard_transfer.py" \
    --model "$MODEL" --v3-dir "$V3_DIR" --summarize-only \
    --out "${OUT_DIR}/bfcl_hard.jsonl" | tee "${OUT_DIR}/bfcl_hard.summary.txt"
}

run_ood_baselines() {
  local MODEL="$1" TAG="$2" BUNDLE="$3" EXTRA_FLAGS="$4"
  local OUT_DIR="results/contextpollute_ood_baselines_${TAG}"
  mkdir -p "$OUT_DIR"
  rm -f "${OUT_DIR}/ood600_baselines_shard"*.jsonl
  echo "=== [Track 2: OOD600 External Baselines Head-to-Head] ${TAG} | GPUs=${GPU_IDS} ==="
  for idx in "${!GPUS[@]}"; do
    # shellcheck disable=SC2086
    CUDA_VISIBLE_DEVICES="${GPUS[$idx]}" "$PYTHON" -u "${SCRIPT_DIR}/run_ood600_baselines_compare.py" \
      --data "$OOD_DATA" --model "$MODEL" --bundle "$BUNDLE" --v3-dir "$V3_DIR" --repo-root "$REPO_ROOT" \
      --max-length 0 --num-shards "$NUM_SHARDS" --shard-idx "$idx" $EXTRA_FLAGS \
      --out "${OUT_DIR}/ood600_baselines_shard${idx}.jsonl" &
  done
  wait
  cat "${OUT_DIR}/ood600_baselines_shard"*.jsonl > "${OUT_DIR}/ood600_baselines.jsonl"
  "$PYTHON" -u "${SCRIPT_DIR}/run_ood600_baselines_compare.py" \
    --model "$MODEL" --v3-dir "$V3_DIR" --summarize-only \
    --out "${OUT_DIR}/ood600_baselines.jsonl" | tee "${OUT_DIR}/ood600_baselines.summary.txt"
}

case "$PHASE" in
  bfcl_qwen4b)
    run_bfcl_hard "$QWEN4B_MODEL" "qwen4b" "results/contextpollute_v4_qwen4b/v4_method_bundle.pt" ""
    ;;
  bfcl_hermes8b)
    run_bfcl_hard "$HERMES8B_MODEL" "hermes3_8b" "results/contextpollute_v4_hermes3_8b/v4_method_bundle.pt" ""
    ;;
  bfcl_llama8b)
    run_bfcl_hard "$LLAMA8B_MODEL" "llama31_8b" "results/contextpollute_v4_llama31_8b/v4_method_bundle.pt" "--uniform-heads"
    ;;
  ood_baselines_qwen4b)
    run_ood_baselines "$QWEN4B_MODEL" "qwen4b" "results/contextpollute_v4_qwen4b/v4_method_bundle.pt" ""
    ;;
  ood_baselines_hermes8b)
    run_ood_baselines "$HERMES8B_MODEL" "hermes3_8b" "results/contextpollute_v4_hermes3_8b/v4_method_bundle.pt" ""
    ;;
  ood_baselines_llama8b)
    run_ood_baselines "$LLAMA8B_MODEL" "llama31_8b" "results/contextpollute_v4_llama31_8b/v4_method_bundle.pt" "--uniform-heads"
    ;;
  all_bfcl)
    run_bfcl_hard "$QWEN4B_MODEL" "qwen4b" "results/contextpollute_v4_qwen4b/v4_method_bundle.pt" ""
    run_bfcl_hard "$HERMES8B_MODEL" "hermes3_8b" "results/contextpollute_v4_hermes3_8b/v4_method_bundle.pt" ""
    ;;
  all_ood_baselines)
    run_ood_baselines "$QWEN4B_MODEL" "qwen4b" "results/contextpollute_v4_qwen4b/v4_method_bundle.pt" ""
    run_ood_baselines "$HERMES8B_MODEL" "hermes3_8b" "results/contextpollute_v4_hermes3_8b/v4_method_bundle.pt" ""
    ;;
  *)
    echo "Unknown phase: $PHASE"
    exit 1
    ;;
esac
