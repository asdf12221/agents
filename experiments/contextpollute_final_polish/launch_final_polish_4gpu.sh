#!/usr/bin/env bash
# ICML 2027 Final Polish Suite on node01 (4x RTX 4090):
#   1. qwen4b_ood_m2   (~8 min) : Qwen3-4B OOD600 with tau=0.55, margin=0.08, max_masked_units=2
#   2. ttft_v2         (~8 min) : GPU-resident TTFT & Prefix-Cache v2 (natural + 25%/50%/75% sweep)
#   3. llama32_uncond  (~15 min): Llama-3.2-3B val1121 strict 5-fold OOF with --call-threshold 0.0
#                                 (Unconditional ReceiptGate, reusing existing OOF bundles)
#   4. llama31_8b      (~35 min): Optional full cross-family suite on Llama-3.1-8B-Instruct
#                                 (set LLAMA8B_MODEL=/path/to/Llama-3.1-8B-Instruct)
#
# Usage:
#   # Run 1 + 2 + 3 immediately (reuses existing models & bundles):
#   bash launch_final_polish_4gpu.sh core
#
#   # Run individual phases:
#   bash launch_final_polish_4gpu.sh qwen4b_ood_m2
#   bash launch_final_polish_4gpu.sh ttft_v2
#   bash launch_final_polish_4gpu.sh llama32_uncond
#   LLAMA8B_MODEL=/home/jingyue/icml2027/models/Llama-3.1-8B-Instruct bash launch_final_polish_4gpu.sh llama31_8b

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-/home/jingyue/icml2027/.envs/commcp/bin/python}"
PHASE="${1:-core}"
V3_DIR="${V3_DIR:-experiments/contextpollute_dual_gate_v3}"
REPO_ROOT="${REPO_ROOT:-third_party/Contextpollute}"
VAL_JSONL="${REPO_ROOT}/data/val.jsonl"
OOD_JSONL="${REPO_ROOT}/data/test_ood_600.jsonl"

QWEN4B_MODEL="${QWEN4B_MODEL:-models/Qwen3-4B}"
QWEN4B_BUNDLE="${QWEN4B_BUNDLE:-results/contextpollute_dual_gate_v3_qwen4b/dual_gate_bundle.pt}"
LLAMA32_MODEL="${LLAMA32_MODEL:-/home/jingyue/icml2027/models/Llama-3.2-3B-Instruct}"
LLAMA32_OOF_BUNDLE="${LLAMA32_OOF_BUNDLE:-results/contextpollute_dual_gate_v3_llama32_3b/dual_gate_oof_bundles.pt}"

GPU_IDS="${GPU_IDS:-1,3}"

export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

IFS=',' read -r -a GPUS <<< "$GPU_IDS"
NUM_SHARDS="${#GPUS[@]}"

run_qwen4b_ood_m2() {
  echo "=== [1/3] Qwen3-4B OOD600 Sweet-Spot (tau=0.55, margin=0.08, max_masked_units=2) ==="
  OUT_DIR="results/contextpollute_gated_eval_v3_qwen4b_ood_m2"
  mkdir -p "$OUT_DIR"
  for idx in "${!GPUS[@]}"; do
    CUDA_VISIBLE_DEVICES="${GPUS[$idx]}" "$PYTHON" -u "${V3_DIR}/run_contextpollute_gated_eval.py" \
      --data "$OOD_JSONL" \
      --model "$QWEN4B_MODEL" \
      --bundle "$QWEN4B_BUNDLE" \
      --repo-root "$REPO_ROOT" \
      --receipt-threshold 0.55 --margin-over-median 0.08 --max-masked-units 2 \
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

run_ttft_v2() {
  echo "=== [2/3] Prefix-Cache & TTFT System Benchmark v2 (GPU-Resident Gate + 25%/50%/75% Sweep) ==="
  OUT_DIR="results/contextpollute_ttft_qwen4b_v2"
  mkdir -p "$OUT_DIR"
  CUDA_VISIBLE_DEVICES="${GPUS[0]}" "$PYTHON" -u "${SCRIPT_DIR}/benchmark_prefix_cache_ttft_v2.py" \
    --data "$VAL_JSONL" \
    --model "$QWEN4B_MODEL" \
    --bundle "$QWEN4B_BUNDLE" \
    --v3-dir "$V3_DIR" \
    --max-samples 100 --max-length 16384 --decode-tokens 32 \
    --position-sweep "0.25,0.50,0.75" --seed 42 \
    --out "${OUT_DIR}/ttft_summary.json" | tee "${OUT_DIR}/ttft_summary.txt"
}

run_llama32_uncond() {
  echo "=== [3/3] Llama-3.2-3B val1121 Strict OOF with Unconditional ReceiptGate (--call-threshold 0.0) ==="
  OUT_DIR="results/contextpollute_gated_eval_v3_llama32_3b_uncond"
  mkdir -p "$OUT_DIR"
  for idx in "${!GPUS[@]}"; do
    CUDA_VISIBLE_DEVICES="${GPUS[$idx]}" "$PYTHON" -u "${V3_DIR}/run_contextpollute_gated_eval.py" \
      --data "$VAL_JSONL" \
      --model "$LLAMA32_MODEL" \
      --oof-bundles "$LLAMA32_OOF_BUNDLE" \
      --repo-root "$REPO_ROOT" \
      --call-threshold 0.0 --receipt-threshold 0.50 --margin-over-median 0.0 --max-masked-units 0 \
      --gamma-suppress 0.85 --start-layer-frac 0.25 \
      --max-length 0 --num-shards "$NUM_SHARDS" --shard-idx "$idx" \
      --out "${OUT_DIR}/val1121_oof_shard${idx}.jsonl" &
  done
  wait
  cat "${OUT_DIR}"/val1121_oof_shard*.jsonl > "${OUT_DIR}/val1121_oof.jsonl"
  "$PYTHON" -u "${V3_DIR}/run_contextpollute_gated_eval.py" \
    --data "$VAL_JSONL" --model "$LLAMA32_MODEL" --repo-root "$REPO_ROOT" \
    --summarize-only --out "${OUT_DIR}/val1121_oof.jsonl" | tee "${OUT_DIR}/val1121_oof.summary.txt"
}

run_llama31_8b() {
  LLAMA8B_MODEL="${LLAMA8B_MODEL:?Set LLAMA8B_MODEL=/path/to/Llama-3.1-8B-Instruct}"
  echo "=== [Optional] Full Cross-Family Suite on Llama-3.1-8B-Instruct ==="
  PYTHON="$PYTHON" MODEL="$LLAMA8B_MODEL" TAG="llama31_8b" REPO_ROOT="$REPO_ROOT" \
    GPU_IDS="$GPU_IDS" MAX_LEN=16384 TAU=0.50 GAMMA=0.85 START_FRAC=0.25 \
    bash "${V3_DIR}/launch_qwen_scaling_4gpu.sh"
}

case "$PHASE" in
  qwen4b_ood_m2) run_qwen4b_ood_m2 ;;
  ttft_v2) run_ttft_v2 ;;
  llama32_uncond) run_llama32_uncond ;;
  core) run_qwen4b_ood_m2; run_ttft_v2; run_llama32_uncond ;;
  llama31_8b) run_llama31_8b ;;
  all) run_qwen4b_ood_m2; run_ttft_v2; run_llama32_uncond; run_llama31_8b ;;
  *) echo "Unknown phase: $PHASE (use qwen4b_ood_m2 | ttft_v2 | llama32_uncond | core | llama31_8b | all)"; exit 1 ;;
esac
