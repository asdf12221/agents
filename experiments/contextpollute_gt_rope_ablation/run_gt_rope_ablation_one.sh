#!/usr/bin/env bash
set -euo pipefail

TAG="${1:-qwen8b}"
PYTHON="${PYTHON:-/home/jingyue/icml2027/.envs/commcp/bin/python}"
GPU_IDS="${GPU_IDS:-4,5,6,7}"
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
TEST_DATA="${REPO_ROOT}/data/test_ood_600.jsonl"
OUT_DIR="results/gt_rope_ablation_${TAG}"
mkdir -p "$OUT_DIR"

IFS=',' read -ra GPUS <<< "$GPU_IDS"
NUM_SHARDS="${#GPUS[@]}"
echo "[INFO] Running Oracle-GT RoPE 2x2 Ablation on ${NUM_SHARDS} GPUs (${GPU_IDS}) for ${TAG}..."

PIDS=()
SHARD_FILES=()
for i in "${!GPUS[@]}"; do
  G="${GPUS[$i]}"
  SF="${OUT_DIR}/gt_rope_ood600.shard${i}.jsonl"
  SHARD_FILES+=("$SF")
  CUDA_VISIBLE_DEVICES="$G" "$PYTHON" "${SCRIPT_DIR}/run_gt_rope_ablation.py" \
    --model "$MODEL_PATH" \
    --data "$TEST_DATA" \
    --out "$SF" \
    --repo-root "$REPO_ROOT" \
    --max-length 16384 \
    --num-shards "$NUM_SHARDS" \
    --shard-idx "$i" \
    --resume \
    > "${OUT_DIR}/shard${i}.log" 2>&1 &
  PIDS+=($!)
done

FAILED=0
for pid in "${PIDS[@]}"; do
  if ! wait "$pid"; then
    FAILED=1
  fi
done
if [[ "$FAILED" -ne 0 ]]; then
  echo "[ERROR] One or more shards failed. Check ${OUT_DIR}/shard*.log"
  exit 1
fi

MERGED="${OUT_DIR}/gt_rope_ood600.jsonl"
cat "${SHARD_FILES[@]}" > "$MERGED"

"$PYTHON" "${SCRIPT_DIR}/run_gt_rope_ablation.py" \
  --model "$MODEL_PATH" \
  --data "$TEST_DATA" \
  --out "$MERGED" \
  --summarize-only \
  | tee "${OUT_DIR}/gt_rope_ood600.summary.txt"
