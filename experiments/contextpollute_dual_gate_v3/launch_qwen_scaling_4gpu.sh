#!/usr/bin/env bash
# End-to-end 4x RTX 4090 launcher for Qwen3-1.7B / Qwen3-4B / Qwen3-8B scaling:
#   1) Stage 0 probe on full val.jsonl (--max-length 16384, seed_id 5-fold OOF)
#   2) Strict 5-fold OOF 5-arm eval on val.jsonl (4-GPU sharded)
#   3) Unseen OOD 5-arm eval on test_ood_600.jsonl (4-GPU sharded)
#
# Usage on node01:
#   MODEL=models/Qwen3-1.7B TAG=qwen1.7b bash launch_qwen_scaling_4gpu.sh
#   MODEL=models/Qwen3-4B   TAG=qwen4b   bash launch_qwen_scaling_4gpu.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-/home/jingyue/icml2027/.envs/commcp/bin/python}"
MODEL="${MODEL:?Set MODEL=/path/to/Qwen3-1.7B or Qwen3-4B}"
TAG="${TAG:?Set TAG=qwen1.7b or qwen4b}"
REPO_ROOT="${REPO_ROOT:-third_party/Contextpollute}"
VAL_JSONL="${VAL_JSONL:-${REPO_ROOT}/data/val.jsonl}"
OOD_JSONL="${OOD_JSONL:-${REPO_ROOT}/data/test_ood_600.jsonl}"
PROBE_DIR="${PROBE_DIR:-results/contextpollute_dual_gate_v3_${TAG}}"
EVAL_DIR="${EVAL_DIR:-results/contextpollute_gated_eval_v3_${TAG}}"
GPU_IDS="${GPU_IDS:-1,3}"
MAX_LEN="${MAX_LEN:-16384}"
EVAL_MAX_LEN="${EVAL_MAX_LEN:-0}"
TAU="${TAU:-0.45}"
MARGIN="${MARGIN:-0.0}"
CAP="${CAP:-0}"
GAMMA="${GAMMA:-0.85}"
START_FRAC="${START_FRAC:-0.25}"

export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

IFS=',' read -r -a GPUS <<< "$GPU_IDS"
NUM_SHARDS="${#GPUS[@]}"

mkdir -p "$PROBE_DIR" "$EVAL_DIR"

echo "=== [1/3] Stage 0 Dual-Gate Probe (max_length=${MAX_LEN}, 5-fold seed_id OOF) ==="
CUDA_VISIBLE_DEVICES="${GPUS[0]}" "$PYTHON" -u "${SCRIPT_DIR}/run_contextpollute_dual_gate_probe.py" \
  --data "$VAL_JSONL" \
  --model "$MODEL" \
  --receipt-feature-mode domain_invariant \
  --max-length "$MAX_LEN" \
  --l2-reg 5.0 \
  --out "$PROBE_DIR"

echo "=== [2/3] Strict 5-Fold OOF Eval on val.jsonl (${NUM_SHARDS} GPUs) ==="
for idx in "${!GPUS[@]}"; do
  CUDA_VISIBLE_DEVICES="${GPUS[$idx]}" "$PYTHON" -u "${SCRIPT_DIR}/run_contextpollute_gated_eval.py" \
    --data "$VAL_JSONL" \
    --model "$MODEL" \
    --oof-bundles "${PROBE_DIR}/dual_gate_oof_bundles.pt" \
    --repo-root "$REPO_ROOT" \
    --receipt-threshold "$TAU" --margin-over-median "$MARGIN" --max-masked-units "$CAP" \
    --gamma-suppress "$GAMMA" --start-layer-frac "$START_FRAC" \
    --max-length "$EVAL_MAX_LEN" --num-shards "$NUM_SHARDS" --shard-idx "$idx" \
    --out "${EVAL_DIR}/val1121_oof_shard${idx}.jsonl" &
done
wait
cat "${EVAL_DIR}"/val1121_oof_shard*.jsonl > "${EVAL_DIR}/val1121_oof.jsonl"
"$PYTHON" -u "${SCRIPT_DIR}/run_contextpollute_gated_eval.py" \
  --data "$VAL_JSONL" --model "$MODEL" --repo-root "$REPO_ROOT" \
  --summarize-only --out "${EVAL_DIR}/val1121_oof.jsonl" | tee "${EVAL_DIR}/val1121_oof.summary.txt"

echo "=== [3/3] Unseen OOD600 Eval (${NUM_SHARDS} GPUs) ==="
for idx in "${!GPUS[@]}"; do
  CUDA_VISIBLE_DEVICES="${GPUS[$idx]}" "$PYTHON" -u "${SCRIPT_DIR}/run_contextpollute_gated_eval.py" \
    --data "$OOD_JSONL" \
    --model "$MODEL" \
    --bundle "${PROBE_DIR}/dual_gate_bundle.pt" \
    --repo-root "$REPO_ROOT" \
    --receipt-threshold "$TAU" --margin-over-median "$MARGIN" --max-masked-units "$CAP" \
    --gamma-suppress "$GAMMA" --start-layer-frac "$START_FRAC" \
    --max-length "$EVAL_MAX_LEN" --num-shards "$NUM_SHARDS" --shard-idx "$idx" \
    --out "${EVAL_DIR}/ood600_shard${idx}.jsonl" &
done
wait
cat "${EVAL_DIR}"/ood600_shard*.jsonl > "${EVAL_DIR}/ood600.jsonl"
"$PYTHON" -u "${SCRIPT_DIR}/run_contextpollute_gated_eval.py" \
  --data "$OOD_JSONL" --model "$MODEL" --repo-root "$REPO_ROOT" \
  --summarize-only --out "${EVAL_DIR}/ood600.jsonl" | tee "${EVAL_DIR}/ood600.summary.txt"
