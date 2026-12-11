#!/usr/bin/env bash
# ContextPollute v9 Paper-Comparison & val1121 OOF Completion Launcher (4-GPU Sharded)
#
# Purpose:
#   1) Direct apples-to-apples comparison with the ContextPollute-Bench paper
#      (arXiv:2608.06057, Oracle-OPD on Qwen3-1.7B and Qwen3-8B):
#        fit v4 bundle -> fit D3 listwise gate -> eval OOD-600 + 5-fold OOF val1121 (+ optional test_indist)
#   2) Complete 5-fold OOF val1121 (and optional test_indist) for the existing 3 models
#      (Qwen3-4B, Hermes-3-8B, Llama-3.1-8B).
#
# Fast core arms (5 arms, ~2x faster than 10-arm full ablation):
#   ARMS="polluted_vanilla,v4_d5_rope4096,d3_d5_rope4096,d3_d2_log_prior,d3_d5_plus_d2"
# Override ARMS=all to run all 10 v9 arms.
#
# Quick usage on node01 (4x RTX 4090):
#   # A. Same-model comparison with original paper (Qwen3-1.7B & Qwen3-8B):
#   GPU_IDS=0,1,2,3 bash launch_v9_paper_compare_4gpu.sh qwen17b_all
#   GPU_IDS=0,1,2,3 bash launch_v9_paper_compare_4gpu.sh qwen8b_all
#
#   # B. Complete val1121 5-fold OOF for existing 3 models:
#   GPU_IDS=0,1,2,3 bash launch_v9_paper_compare_4gpu.sh existing3_val
#
#   # C. Generate Markdown + LaTeX comparison table vs arXiv:2608.06057:
#   bash launch_v9_paper_compare_4gpu.sh summarize

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-/home/jingyue/icml2027/.envs/commcp/bin/python}"
PHASE="${1:-qwen17b_all}"

V3_DIR="${V3_DIR:-experiments/contextpollute_dual_gate_v3}"
V4_DIR="${V4_DIR:-experiments/contextpollute_v4_methods}"
V7_DIR="${V7_DIR:-experiments/contextpollute_v7_elegant}"
V9_DIR="${V9_DIR:-experiments/contextpollute_v9_d3_rope}"
REPO_ROOT="${REPO_ROOT:-third_party/Contextpollute}"

# Model paths (override via env vars if your local checkpoint directory differs)
QWEN17B_MODEL="${QWEN17B_MODEL:-models/Qwen3-1.7B}"
QWEN4B_MODEL="${QWEN4B_MODEL:-models/Qwen3-4B}"
QWEN8B_MODEL="${QWEN8B_MODEL:-models/Qwen3-8B}"
LLAMA8B_MODEL="${LLAMA8B_MODEL:-/home/jingyue/icml2027/models/Llama-3.1-8B-Instruct}"
HERMES8B_MODEL="${HERMES8B_MODEL:-models/Hermes-3-Llama-3.1-8B}"

# Data splits
VAL_DATA="${VAL_DATA:-${REPO_ROOT}/data/val.jsonl}"
OOD_DATA="${OOD_DATA:-${REPO_ROOT}/data/test_ood_600.jsonl}"
INDIST_DATA="${INDIST_DATA:-${REPO_ROOT}/data/test_indist.jsonl}"

GPU_IDS="${GPU_IDS:-0,1,2,3}"
# Default to the 5 core arms (vanilla + v4_d5 + D3+D5 + D3+D2 + D3+D5+D2) for 2x speedup
ARMS="${ARMS:-polluted_vanilla,v4_d5_rope4096,d3_d5_rope4096,d3_d2_log_prior,d3_d5_plus_d2}"

export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

IFS=',' read -r -a GPUS <<< "$GPU_IDS"
NUM_SHARDS="${#GPUS[@]}"

fit_v4_and_d3() {
  local MODEL="$1" TAG="$2" DEC_L="$3" RCPT_LS="$4"
  local V4_OUT="results/contextpollute_v4_${TAG}"
  local V7_OUT="results/contextpollute_v7_elegant_${TAG}"
  mkdir -p "$V4_OUT" "$V7_OUT"

  if [[ ! -f "${V4_OUT}/v4_method_bundle.pt" || "${FORCE_REFIT:-0}" == "1" ]]; then
    echo "=== [Step 1/2: Fit v4 Bundle] ${TAG} (dec=L${DEC_L}, rcpt=L${RCPT_LS}) ==="
    CUDA_VISIBLE_DEVICES="${GPUS[0]}" "$PYTHON" -u "${V4_DIR}/fit_v4_method_artifacts.py" \
      --val "$VAL_DATA" --model "$MODEL" --v3-dir "$V3_DIR" \
      --dec-layer "$DEC_L" --rcpt-layers "$RCPT_LS" --subspace-rank 8 \
      --max-kv-calib-samples 400 --max-length 16384 \
      --out "${V4_OUT}/v4_method_bundle.pt"
  else
    echo "=== [Skip v4 Bundle] Found existing ${V4_OUT}/v4_method_bundle.pt ==="
  fi

  if [[ ! -f "${V7_OUT}/d3_listwise_gate.pt" || "${FORCE_REFIT:-0}" == "1" ]]; then
    echo "=== [Step 2/2: Fit D3 Listwise Gate] ${TAG} (rcpt=L${RCPT_LS}, rank=64, 5-fold OOF + OOD600) ==="
    CUDA_VISIBLE_DEVICES="${GPUS[0]}" "$PYTHON" -u "${V7_DIR}/fit_d3_listwise_gate.py" \
      --val "$VAL_DATA" --ood "$OOD_DATA" --model "$MODEL" --rcpt-layers "$RCPT_LS" \
      --v3-dir "$V3_DIR" --rank 64 --epochs 12 \
      --out "${V7_OUT}/d3_listwise_gate.pt" | tee "${V7_OUT}/d3_listwise_gate.summary.txt"
  else
    echo "=== [Skip D3 Gate] Found existing ${V7_OUT}/d3_listwise_gate.pt ==="
  fi
}

run_v9_split() {
  local MODEL="$1" TAG="$2" DATA="$3" SPLIT="$4" EXTRA_FLAGS="$5"
  local BUNDLE="results/contextpollute_v4_${TAG}/v4_method_bundle.pt"
  local D3_CKPT="results/contextpollute_v7_elegant_${TAG}/d3_listwise_gate.pt"
  local OUT_DIR="results/contextpollute_v9_d3_rope_${TAG}"

  if [[ ! -f "$DATA" ]]; then
    echo "[WARN] Data file not found, skipping ${TAG}/${SPLIT}: ${DATA}"
    return 0
  fi
  if [[ ! -f "$BUNDLE" ]]; then
    echo "[ERROR] Missing ${BUNDLE}. Run fit phase first (e.g. ${TAG}_fit)."
    exit 1
  fi
  if [[ ! -f "$D3_CKPT" ]]; then
    echo "[ERROR] Missing ${D3_CKPT}. Run fit phase first (e.g. ${TAG}_fit)."
    exit 1
  fi

  mkdir -p "$OUT_DIR"
  rm -f "${OUT_DIR}/${SPLIT}_v9_shard"*.jsonl
  echo "=== [v9 Eval] ${TAG} | ${SPLIT} | GPUs=${GPU_IDS} | ARMS=${ARMS} ==="
  for idx in "${!GPUS[@]}"; do
    # shellcheck disable=SC2086
    CUDA_VISIBLE_DEVICES="${GPUS[$idx]}" "$PYTHON" -u "${V9_DIR}/run_v9_d3_rope_eval.py" \
      --data "$DATA" --model "$MODEL" --bundle "$BUNDLE" --d3-ckpt "$D3_CKPT" \
      --v3-dir "$V3_DIR" --repo-root "$REPO_ROOT" \
      --arms "$ARMS" --max-length 0 --num-shards "$NUM_SHARDS" --shard-idx "$idx" $EXTRA_FLAGS \
      --out "${OUT_DIR}/${SPLIT}_v9_shard${idx}.jsonl" &
  done
  wait
  cat "${OUT_DIR}/${SPLIT}_v9_shard"*.jsonl > "${OUT_DIR}/${SPLIT}_v9.jsonl"
  "$PYTHON" -u "${V9_DIR}/run_v9_d3_rope_eval.py" \
    --model "$MODEL" --v3-dir "$V3_DIR" --summarize-only \
    --out "${OUT_DIR}/${SPLIT}_v9.jsonl" | tee "${OUT_DIR}/${SPLIT}_v9.summary.txt"
}

run_summarize() {
  "$PYTHON" -u "${SCRIPT_DIR}/summarize_paper_compare.py" \
    --results-dir results \
    --out-md results/paper_compare_table.md
}

case "$PHASE" in
  # --- Qwen3-1.7B (28 layers: dec=19, rcpt=12,16) ---
  qwen17b_fit)
    fit_v4_and_d3 "$QWEN17B_MODEL" "qwen1.7b" 19 "12,16"
    ;;
  qwen17b_ood)
    run_v9_split "$QWEN17B_MODEL" "qwen1.7b" "$OOD_DATA" "ood600" ""
    ;;
  qwen17b_val)
    run_v9_split "$QWEN17B_MODEL" "qwen1.7b" "$VAL_DATA" "val1121" "--use-oof"
    ;;
  qwen17b_indist)
    run_v9_split "$QWEN17B_MODEL" "qwen1.7b" "$INDIST_DATA" "test_indist" ""
    ;;
  qwen17b_all)
    fit_v4_and_d3 "$QWEN17B_MODEL" "qwen1.7b" 19 "12,16"
    run_v9_split "$QWEN17B_MODEL" "qwen1.7b" "$OOD_DATA" "ood600" ""
    run_v9_split "$QWEN17B_MODEL" "qwen1.7b" "$VAL_DATA" "val1121" "--use-oof"
    run_v9_split "$QWEN17B_MODEL" "qwen1.7b" "$INDIST_DATA" "test_indist" ""
    run_summarize
    ;;

  # --- Qwen3-8B (36 layers: dec=24, rcpt=16,20) ---
  qwen8b_fit)
    fit_v4_and_d3 "$QWEN8B_MODEL" "qwen8b" 24 "16,20"
    ;;
  qwen8b_ood)
    run_v9_split "$QWEN8B_MODEL" "qwen8b" "$OOD_DATA" "ood600" ""
    ;;
  qwen8b_val)
    run_v9_split "$QWEN8B_MODEL" "qwen8b" "$VAL_DATA" "val1121" "--use-oof"
    ;;
  qwen8b_indist)
    run_v9_split "$QWEN8B_MODEL" "qwen8b" "$INDIST_DATA" "test_indist" ""
    ;;
  qwen8b_all)
    fit_v4_and_d3 "$QWEN8B_MODEL" "qwen8b" 24 "16,20"
    run_v9_split "$QWEN8B_MODEL" "qwen8b" "$OOD_DATA" "ood600" ""
    run_v9_split "$QWEN8B_MODEL" "qwen8b" "$VAL_DATA" "val1121" "--use-oof"
    run_v9_split "$QWEN8B_MODEL" "qwen8b" "$INDIST_DATA" "test_indist" ""
    run_summarize
    ;;

  # --- Existing 3 models: val1121 (strict 5-fold OOF) & optional test_indist ---
  qwen4b_val)
    run_v9_split "$QWEN4B_MODEL" "qwen4b" "$VAL_DATA" "val1121" "--use-oof"
    ;;
  hermes8b_val)
    run_v9_split "$HERMES8B_MODEL" "hermes3_8b" "$VAL_DATA" "val1121" "--use-oof"
    ;;
  llama8b_val)
    run_v9_split "$LLAMA8B_MODEL" "llama31_8b" "$VAL_DATA" "val1121" "--use-oof --uniform-heads"
    ;;
  existing3_val)
    run_v9_split "$QWEN4B_MODEL" "qwen4b" "$VAL_DATA" "val1121" "--use-oof"
    run_v9_split "$HERMES8B_MODEL" "hermes3_8b" "$VAL_DATA" "val1121" "--use-oof"
    run_v9_split "$LLAMA8B_MODEL" "llama31_8b" "$VAL_DATA" "val1121" "--use-oof --uniform-heads"
    run_summarize
    ;;
  existing3_indist)
    run_v9_split "$QWEN4B_MODEL" "qwen4b" "$INDIST_DATA" "test_indist" ""
    run_v9_split "$HERMES8B_MODEL" "hermes3_8b" "$INDIST_DATA" "test_indist" ""
    run_v9_split "$LLAMA8B_MODEL" "llama31_8b" "$INDIST_DATA" "test_indist" "--uniform-heads"
    run_summarize
    ;;

  # --- Everything in one run ---
  all_paper_compare)
    fit_v4_and_d3 "$QWEN17B_MODEL" "qwen1.7b" 19 "12,16"
    run_v9_split "$QWEN17B_MODEL" "qwen1.7b" "$OOD_DATA" "ood600" ""
    run_v9_split "$QWEN17B_MODEL" "qwen1.7b" "$VAL_DATA" "val1121" "--use-oof"
    fit_v4_and_d3 "$QWEN8B_MODEL" "qwen8b" 24 "16,20"
    run_v9_split "$QWEN8B_MODEL" "qwen8b" "$OOD_DATA" "ood600" ""
    run_v9_split "$QWEN8B_MODEL" "qwen8b" "$VAL_DATA" "val1121" "--use-oof"
    run_v9_split "$QWEN4B_MODEL" "qwen4b" "$VAL_DATA" "val1121" "--use-oof"
    run_v9_split "$HERMES8B_MODEL" "hermes3_8b" "$VAL_DATA" "val1121" "--use-oof"
    run_v9_split "$LLAMA8B_MODEL" "llama31_8b" "$VAL_DATA" "val1121" "--use-oof --uniform-heads"
    run_summarize
    ;;

  summarize)
    run_summarize
    ;;

  *)
    echo "Unknown phase: $PHASE"
    echo "Valid phases:"
    echo "  qwen17b_fit | qwen17b_ood | qwen17b_val | qwen17b_indist | qwen17b_all"
    echo "  qwen8b_fit  | qwen8b_ood  | qwen8b_val  | qwen8b_indist  | qwen8b_all"
    echo "  qwen4b_val  | hermes8b_val | llama8b_val | existing3_val | existing3_indist"
    echo "  all_paper_compare | summarize"
    exit 1
    ;;
esac
