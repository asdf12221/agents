#!/usr/bin/env bash
# Next-Stage ICML 2027 Completion Suite on node01 (4x RTX 4090):
#   Phase A (~10 min): Qwen3-4B OOD600 sparse-FP fix (tau=0.55, max_masked_units=1)
#                      reusing existing v3 16k bundle.
#   Phase B (~10 min): Prefix-Cache Hit Rate & TTFT System Benchmark (Qwen3-4B).
#   Phase C (~35 min): Cross-family generalization on Llama-3.1-8B-Instruct (or
#                      Llama-3.2-3B-Instruct): Stage 0 + strict 5-fold OOF val1121 + OOD600.
#
# Usage:
#   # Run Phase A + B immediately (no Llama path needed):
#   bash launch_next_experiments_4gpu.sh ab
#
#   # Run Phase C (cross-family Llama):
#   LLAMA_MODEL=/path/to/Llama-3.1-8B-Instruct LLAMA_TAG=llama31_8b bash launch_next_experiments_4gpu.sh c
#
#   # Run all three phases:
#   LLAMA_MODEL=/path/to/Llama-3.1-8B-Instruct LLAMA_TAG=llama31_8b bash launch_next_experiments_4gpu.sh all

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-/home/jingyue/icml2027/.envs/commcp/bin/python}"
PHASE="${1:-ab}"
V3_DIR="${V3_DIR:-experiments/contextpollute_dual_gate_v3}"
REPO_ROOT="${REPO_ROOT:-third_party/Contextpollute}"
VAL_JSONL="${REPO_ROOT}/data/val.jsonl"
OOD_JSONL="${REPO_ROOT}/data/test_ood_600.jsonl"
QWEN4B_MODEL="${QWEN4B_MODEL:-models/Qwen3-4B}"
QWEN4B_BUNDLE="${QWEN4B_BUNDLE:-results/contextpollute_dual_gate_v3_qwen4b/dual_gate_bundle.pt}"
GPU_IDS="${GPU_IDS:-1,3}"

export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

IFS=',' read -r -a GPUS <<< "$GPU_IDS"
NUM_SHARDS="${#GPUS[@]}"

run_phase_a() {
  echo "=== [Phase A] Qwen3-4B OOD600 Sparse-FP Fix (tau=0.55, margin=0.08, max_masked_units=1) ==="
  OUT_DIR="results/contextpollute_gated_eval_v3_qwen4b_ood_sparse"
  mkdir -p "$OUT_DIR"
  for idx in "${!GPUS[@]}"; do
    CUDA_VISIBLE_DEVICES="${GPUS[$idx]}" "$PYTHON" -u "${V3_DIR}/run_contextpollute_gated_eval.py" \
      --data "$OOD_JSONL" \
      --model "$QWEN4B_MODEL" \
      --bundle "$QWEN4B_BUNDLE" \
      --repo-root "$REPO_ROOT" \
      --receipt-threshold 0.55 --margin-over-median 0.08 --max-masked-units 1 \
      --gamma-suppress 0.85 --start-layer-frac 0.25 \
      --max-length 0 --num-shards "$NUM_SHARDS" --shard-idx "$idx" \
      --out "${OUT_DIR}/ood600_shard${idx}.jsonl" &
  done
  wait
  cat "${OUT_DIR}"/ood600_shard*.jsonl > "${OUT_DIR}/ood600.jsonl"
  "$PYTHON" -u "${V3_DIR}/run_contextpollute_gated_eval.py" \
    --data "$OOD_JSONL" --model "$QWEN4B_MODEL" --repo-root "$REPO_ROOT" \
    --summarize-only --out "${OUT_DIR}/ood600.jsonl" | tee "${OUT_DIR}/ood600.summary.txt"
}

run_phase_b() {
  echo "=== [Phase B] Prefix-Cache & TTFT System Benchmark (Qwen3-4B, 100 samples) ==="
  mkdir -p results/contextpollute_ttft_qwen4b
  CUDA_VISIBLE_DEVICES="${GPUS[0]}" "$PYTHON" -u "${SCRIPT_DIR}/benchmark_prefix_cache_ttft.py" \
    --data "$VAL_JSONL" \
    --model "$QWEN4B_MODEL" \
    --bundle "$QWEN4B_BUNDLE" \
    --v3-dir "$V3_DIR" \
    --max-samples 100 --max-length 16384 --decode-tokens 32 --seed 42 \
    --out results/contextpollute_ttft_qwen4b/ttft_summary.json | tee results/contextpollute_ttft_qwen4b/ttft_summary.txt
}

run_phase_c() {
  LLAMA_MODEL="${LLAMA_MODEL:?Set LLAMA_MODEL=/path/to/Llama-3.1-8B-Instruct or Llama-3.2-3B-Instruct}"
  LLAMA_TAG="${LLAMA_TAG:-llama}"
  echo "=== [Phase C] Cross-Family Generalization (${LLAMA_TAG}) ==="
  PYTHON="$PYTHON" MODEL="$LLAMA_MODEL" TAG="$LLAMA_TAG" REPO_ROOT="$REPO_ROOT" \
    GPU_IDS="$GPU_IDS" MAX_LEN=16384 TAU=0.50 GAMMA=0.85 START_FRAC=0.25 \
    bash "${V3_DIR}/launch_qwen_scaling_4gpu.sh"
}

case "$PHASE" in
  a) run_phase_a ;;
  b) run_phase_b ;;
  ab) run_phase_a; run_phase_b ;;
  c) run_phase_c ;;
  all) run_phase_a; run_phase_b; run_phase_c ;;
  *) echo "Unknown phase: $PHASE (use a | b | ab | c | all)"; exit 1 ;;
esac
