#!/usr/bin/env bash
# 4-Direction Optimization & Ablation Suite Launcher on node01 (4x RTX 4090)
#
# Phases:
#   d2_probe   (~4 min)  : Direction 2a [mean+last] pooling & 2-layer fusion probe ablation (Qwen3-4B)
#   d1_4b_ood  (~12 min) : Directions 1, 2b, 3, 4 + Strong Prompting on Qwen3-4B OOD600
#   d1_4b_val  (~22 min) : Directions 1, 2b, 3, 4 + Strong Prompting on Qwen3-4B val1121 (strict OOF)
#   d4_llama   (~15 min) : Direction 4 Risk-Aware Adaptive Gating + Soft-KV on Llama-3.2-3B val1121
#
# Usage:
#   # Quickest high-value test (~16 min: probe ablation + Qwen3-4B OOD600 all arms + reversible check):
#   bash launch_optim_suite_4gpu.sh fast
#
#   # Full suite (~50 min):
#   bash launch_optim_suite_4gpu.sh all

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-/home/jingyue/icml2027/.envs/commcp/bin/python}"
PHASE="${1:-fast}"
V3_DIR="${V3_DIR:-experiments/contextpollute_dual_gate_v3}"
REPO_ROOT="${REPO_ROOT:-third_party/Contextpollute}"
VAL_JSONL="${REPO_ROOT}/data/val.jsonl"
OOD_JSONL="${REPO_ROOT}/data/test_ood_600.jsonl"

QWEN4B_MODEL="${QWEN4B_MODEL:-models/Qwen3-4B}"
QWEN4B_BUNDLE="${QWEN4B_BUNDLE:-results/contextpollute_dual_gate_v3_qwen4b/dual_gate_bundle.pt}"
QWEN4B_OOF="${QWEN4B_OOF:-results/contextpollute_dual_gate_v3_qwen4b/dual_gate_oof_bundles.pt}"
LLAMA32_MODEL="${LLAMA32_MODEL:-/home/jingyue/icml2027/models/Llama-3.2-3B-Instruct}"
LLAMA32_OOF="${LLAMA32_OOF:-results/contextpollute_dual_gate_v3_llama32_3b/dual_gate_oof_bundles.pt}"

GPU_IDS="${GPU_IDS:-1,3}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

IFS=',' read -r -a GPUS <<< "$GPU_IDS"
NUM_SHARDS="${#GPUS[@]}"

run_d2_probe() {
  echo "=== [Direction 2a] Qwen3-4B Probe Pooling ([mean+last]) & 2-Layer Fusion Ablation ==="
  OUT_DIR="results/contextpollute_optim_qwen4b"
  mkdir -p "$OUT_DIR"
  CUDA_VISIBLE_DEVICES="${GPUS[0]}" "$PYTHON" -u "${SCRIPT_DIR}/run_probe_pooling_ablation.py" \
    --val "$VAL_JSONL" --ood "$OOD_JSONL" \
    --model "$QWEN4B_MODEL" --v3-dir "$V3_DIR" --layers "16,20" \
    --out "${OUT_DIR}/probe_pooling_ablation.json" | tee "${OUT_DIR}/probe_pooling_ablation.txt"
}

run_d1_4b_ood() {
  echo "=== [Directions 1/2b/3/4 + Strong Prompt] Qwen3-4B OOD600 ==="
  OUT_DIR="results/contextpollute_optim_qwen4b"
  mkdir -p "$OUT_DIR"
  for idx in "${!GPUS[@]}"; do
    REV_N=$([ "$idx" -eq 0 ] && echo 20 || echo 0)
    CUDA_VISIBLE_DEVICES="${GPUS[$idx]}" "$PYTHON" -u "${SCRIPT_DIR}/run_optim_directions_eval.py" \
      --data "$OOD_JSONL" --model "$QWEN4B_MODEL" --bundle "$QWEN4B_BUNDLE" \
      --v3-dir "$V3_DIR" --repo-root "$REPO_ROOT" \
      --receipt-threshold 0.55 --margin-over-median 0.08 --max-masked-units 2 \
      --vanilla-ocr 0.20 --verify-reversible "$REV_N" \
      --max-length 0 --num-shards "$NUM_SHARDS" --shard-idx "$idx" \
      --out "${OUT_DIR}/ood600_optim_shard${idx}.jsonl" &
  done
  wait
  cat "${OUT_DIR}"/ood600_optim_shard*.jsonl > "${OUT_DIR}/ood600_optim.jsonl"
  "$PYTHON" -u "${SCRIPT_DIR}/run_optim_directions_eval.py" \
    --data "$OOD_JSONL" --model "$QWEN4B_MODEL" --v3-dir "$V3_DIR" --repo-root "$REPO_ROOT" \
    --summarize-only --out "${OUT_DIR}/ood600_optim.jsonl" | tee "${OUT_DIR}/ood600_optim.summary.txt"
}

run_d1_4b_val() {
  echo "=== [Directions 1/2b/3/4 + Strong Prompt] Qwen3-4B val1121 (Strict 5-Fold OOF) ==="
  OUT_DIR="results/contextpollute_optim_qwen4b"
  mkdir -p "$OUT_DIR"
  for idx in "${!GPUS[@]}"; do
    CUDA_VISIBLE_DEVICES="${GPUS[$idx]}" "$PYTHON" -u "${SCRIPT_DIR}/run_optim_directions_eval.py" \
      --data "$VAL_JSONL" --model "$QWEN4B_MODEL" --oof-bundles "$QWEN4B_OOF" \
      --v3-dir "$V3_DIR" --repo-root "$REPO_ROOT" \
      --receipt-threshold 0.50 --margin-over-median 0.0 --max-masked-units 0 \
      --vanilla-ocr 0.20 --verify-reversible 0 \
      --max-length 0 --num-shards "$NUM_SHARDS" --shard-idx "$idx" \
      --out "${OUT_DIR}/val1121_optim_shard${idx}.jsonl" &
  done
  wait
  cat "${OUT_DIR}"/val1121_optim_shard*.jsonl > "${OUT_DIR}/val1121_optim.jsonl"
  "$PYTHON" -u "${SCRIPT_DIR}/run_optim_directions_eval.py" \
    --data "$VAL_JSONL" --model "$QWEN4B_MODEL" --v3-dir "$V3_DIR" --repo-root "$REPO_ROOT" \
    --summarize-only --out "${OUT_DIR}/val1121_optim.jsonl" | tee "${OUT_DIR}/val1121_optim.summary.txt"
}

run_d4_llama() {
  echo "=== [Direction 4 Risk-Adaptive + Soft-KV] Llama-3.2-3B val1121 (Strict 5-Fold OOF) ==="
  OUT_DIR="results/contextpollute_optim_llama32_3b"
  mkdir -p "$OUT_DIR"
  for idx in "${!GPUS[@]}"; do
    CUDA_VISIBLE_DEVICES="${GPUS[$idx]}" "$PYTHON" -u "${SCRIPT_DIR}/run_optim_directions_eval.py" \
      --data "$VAL_JSONL" --model "$LLAMA32_MODEL" --oof-bundles "$LLAMA32_OOF" \
      --v3-dir "$V3_DIR" --repo-root "$REPO_ROOT" \
      --receipt-threshold 0.50 --margin-over-median 0.0 --max-masked-units 0 \
      --vanilla-ocr 0.96 --verify-reversible 0 --skip-strong-prompt \
      --max-length 0 --num-shards "$NUM_SHARDS" --shard-idx "$idx" \
      --out "${OUT_DIR}/val1121_optim_shard${idx}.jsonl" &
  done
  wait
  cat "${OUT_DIR}"/val1121_optim_shard*.jsonl > "${OUT_DIR}/val1121_optim.jsonl"
  "$PYTHON" -u "${SCRIPT_DIR}/run_optim_directions_eval.py" \
    --data "$VAL_JSONL" --model "$LLAMA32_MODEL" --v3-dir "$V3_DIR" --repo-root "$REPO_ROOT" \
    --summarize-only --out "${OUT_DIR}/val1121_optim.jsonl" | tee "${OUT_DIR}/val1121_optim.summary.txt"
}

case "$PHASE" in
  d2_probe) run_d2_probe ;;
  d1_4b_ood) run_d1_4b_ood ;;
  d1_4b_val) run_d1_4b_val ;;
  d4_llama) run_d4_llama ;;
  fast) run_d2_probe; run_d1_4b_ood ;;
  all) run_d2_probe; run_d1_4b_ood; run_d1_4b_val; run_d4_llama ;;
  *) echo "Unknown phase: $PHASE (use d2_probe | d1_4b_ood | d1_4b_val | d4_llama | fast | all)"; exit 1 ;;
esac
