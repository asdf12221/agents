#!/usr/bin/env bash
# Launch 4-GPU sharded OOD-600 dual-view evaluation for ContextPollute v22 (Elegant-5)
# Usage:
#   GPU_IDS=0,1,2,3 bash experiments/contextpollute_v22_elegant5/launch_v22_4gpu.sh models/Qwen3-8B results/contextpollute_v22_elegant5_qwen8b all
set -euo pipefail

PYTHON="${PYTHON:-/home/jingyue/icml2027/.envs/commcp/bin/python}"
MODEL="${1:-models/Qwen3-8B}"
OUT_DIR="${2:-results/contextpollute_v22_elegant5_qwen8b}"
ARMS="${3:-all}"
DATA="${4:-third_party/Contextpollute/data/test_ood_600.jsonl}"
GPU_IDS="${GPU_IDS:-0,1,2,3}"
MAX_SAMPLES="${MAX_SAMPLES:-0}"

export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export HF_HUB_OFFLINE=1

IFS=',' read -r -a GPUS <<< "$GPU_IDS"
NUM_SHARDS="${#GPUS[@]}"

mkdir -p "$OUT_DIR"

SHARD_LIST=""
for idx in "${!GPUS[@]}"; do
  CUDA_VISIBLE_DEVICES="${GPUS[$idx]}" "$PYTHON" -u experiments/contextpollute_v22_elegant5/run_v22_ood_eval.py \
    --data "$DATA" \
    --model "$MODEL" \
    --out "$OUT_DIR/shard_${idx}.jsonl" \
    --arms "$ARMS" \
    --max-samples "$MAX_SAMPLES" \
    --num-shards "$NUM_SHARDS" \
    --shard-idx "$idx" \
    --offload-base-kv \
    --resume \
    > "$OUT_DIR/shard_${idx}.log" 2>&1 &
  if [ -z "$SHARD_LIST" ]; then
    SHARD_LIST="$OUT_DIR/shard_${idx}.jsonl"
  else
    SHARD_LIST="${SHARD_LIST},$OUT_DIR/shard_${idx}.jsonl"
  fi
done

wait

cat "$OUT_DIR"/shard_*.jsonl > "$OUT_DIR/ood600.jsonl"

"$PYTHON" -u experiments/contextpollute_v22_elegant5/run_v22_ood_eval.py \
  --data "$DATA" \
  --model "$MODEL" \
  --out "$SHARD_LIST" \
  --arms "$ARMS" \
  --summarize-only \
  | tee "$OUT_DIR/ood600.summary.txt"
