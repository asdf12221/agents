#!/usr/bin/env bash
# v5 Cross-Field Modules Launcher on node01 (4x RTX 4090)
#
# Arm Groups:
#   - ai_batch   : #11 Rank-1 Safety, #12 TIES-KV, #13 Contrastive, #14 Length-Diluted, #15 Outlier-Clamp
#   - geom_batch : #3 Sink-Anchor, #4 Null-Space, #6 High-Freq, #7 LEACE, #9 Anti-Query K-Repel
#   - all        : All 10 modules + polluted_vanilla + head_cal_anchor
#
# Quickest Usage (reuses existing v4_method_bundle.pt, <1 min calibration!):
#   # Run this round's 5 new AI modules (#11-#15) on Qwen3-4B OOD600 (~8 min on 4 GPUs):
#   GPU_IDS=0,1,2,3 bash launch_v5_crossfield_4gpu.sh qwen4b_ai_ood
#
#   # Run ALL 10 shortlisted modules (#3,#4,#6,#7,#9,#11-#15) on Qwen3-4B OOD600 (~15 min on 4 GPUs):
#   GPU_IDS=0,1,2,3 bash launch_v5_crossfield_4gpu.sh qwen4b_all_ood
#
#   # Run strict 5-fold OOF val1121 for the 5 AI modules (~14 min on 4 GPUs):
#   GPU_IDS=0,1,2,3 bash launch_v5_crossfield_4gpu.sh qwen4b_ai_val
#
#   # Run Llama-3.1-8B AI batch OOD600 (after llama8b v4 bundle exists):
#   GPU_IDS=0,1,2,3 bash launch_v5_crossfield_4gpu.sh llama8b_ai_ood

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-/home/jingyue/icml2027/.envs/commcp/bin/python}"
PHASE="${1:-qwen4b_ai_ood}"
V3_DIR="${V3_DIR:-experiments/contextpollute_dual_gate_v3}"
REPO_ROOT="${REPO_ROOT:-third_party/Contextpollute}"
VAL_JSONL="${REPO_ROOT}/data/val.jsonl"
OOD_JSONL="${REPO_ROOT}/data/test_ood_600.jsonl"

QWEN4B_MODEL="${QWEN4B_MODEL:-models/Qwen3-4B}"
LLAMA8B_MODEL="${LLAMA8B_MODEL:-/home/jingyue/icml2027/models/Llama-3.1-8B-Instruct}"
GPU_IDS="${GPU_IDS:-0,1,2,3}"

export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

IFS=',' read -r -a GPUS <<< "$GPU_IDS"
NUM_SHARDS="${#GPUS[@]}"

fit_v5() {
  local MODEL="$1" TAG="$2" V4_BUNDLE="$3"
  local OUT_DIR="results/contextpollute_v5_${TAG}"
  local V5_BUNDLE="${OUT_DIR}/v5_crossfield_bundle.pt"
  mkdir -p "$OUT_DIR"
  if [[ -f "$V5_BUNDLE" ]]; then
    echo "=== [Fit v5] Reusing existing ${V5_BUNDLE} ==="
    return 0
  fi
  echo "=== [Fit v5] ${TAG} (reusing v4 probe from ${V4_BUNDLE}) ==="
  CUDA_VISIBLE_DEVICES="${GPUS[0]}" "$PYTHON" -u "${SCRIPT_DIR}/fit_v5_crossfield_artifacts.py" \
    --val "$VAL_JSONL" --model "$MODEL" --v4-bundle "$V4_BUNDLE" --v3-dir "$V3_DIR" \
    --max-kv-calib-samples 400 --nullspace-rank 8 --clean-keep-rank 8 --ties-top-frac 0.35 \
    --out "$V5_BUNDLE"
}

eval_v5_split() {
  local MODEL="$1" TAG="$2" ARM_GROUP="$3" SPLIT_NAME="$4" DATA_PATH="$5" EXTRA_FLAGS="$6"
  local OUT_DIR="results/contextpollute_v5_${TAG}"
  local V5_BUNDLE="${OUT_DIR}/v5_crossfield_bundle.pt"
  mkdir -p "$OUT_DIR"
  echo "=== [Eval v5] ${TAG} | group=${ARM_GROUP} | split=${SPLIT_NAME} | GPUs=${GPU_IDS} ==="
  for idx in "${!GPUS[@]}"; do
    CUDA_VISIBLE_DEVICES="${GPUS[$idx]}" "$PYTHON" -u "${SCRIPT_DIR}/run_v5_crossfield_eval.py" \
      --data "$DATA_PATH" --model "$MODEL" --v5-bundle "$V5_BUNDLE" \
      --arm-group "$ARM_GROUP" --v3-dir "$V3_DIR" --repo-root "$REPO_ROOT" \
      $EXTRA_FLAGS \
      --max-length 0 --num-shards "$NUM_SHARDS" --shard-idx "$idx" \
      --out "${OUT_DIR}/${SPLIT_NAME}_shard${idx}.jsonl" &
  done
  wait
  cat "${OUT_DIR}/${SPLIT_NAME}"_shard*.jsonl > "${OUT_DIR}/${SPLIT_NAME}.jsonl"
  "$PYTHON" -u "${SCRIPT_DIR}/run_v5_crossfield_eval.py" \
    --data "$DATA_PATH" --model "$MODEL" --v3-dir "$V3_DIR" --repo-root "$REPO_ROOT" \
    --summarize-only --out "${OUT_DIR}/${SPLIT_NAME}.jsonl" | tee "${OUT_DIR}/${SPLIT_NAME}.summary.txt"
}

case "$PHASE" in
  qwen4b_ai_ood)
    fit_v5 "$QWEN4B_MODEL" "qwen4b" "results/contextpollute_v4_qwen4b/v4_method_bundle.pt"
    eval_v5_split "$QWEN4B_MODEL" "qwen4b" "ai_batch" "ood600_v5_ai" "$OOD_JSONL" "--receipt-threshold 0.55 --margin-over-median 0.08 --max-masked-units 0"
    ;;
  qwen4b_geom_ood)
    fit_v5 "$QWEN4B_MODEL" "qwen4b" "results/contextpollute_v4_qwen4b/v4_method_bundle.pt"
    eval_v5_split "$QWEN4B_MODEL" "qwen4b" "geom_batch" "ood600_v5_geom" "$OOD_JSONL" "--receipt-threshold 0.55 --margin-over-median 0.08 --max-masked-units 0"
    ;;
  qwen4b_all_ood)
    fit_v5 "$QWEN4B_MODEL" "qwen4b" "results/contextpollute_v4_qwen4b/v4_method_bundle.pt"
    eval_v5_split "$QWEN4B_MODEL" "qwen4b" "all" "ood600_v5_all" "$OOD_JSONL" "--receipt-threshold 0.55 --margin-over-median 0.08 --max-masked-units 0"
    ;;
  qwen4b_ai_val)
    fit_v5 "$QWEN4B_MODEL" "qwen4b" "results/contextpollute_v4_qwen4b/v4_method_bundle.pt"
    eval_v5_split "$QWEN4B_MODEL" "qwen4b" "ai_batch" "val1121_v5_ai_oof" "$VAL_JSONL" "--use-oof --receipt-threshold 0.50 --margin-over-median 0.0 --max-masked-units 0"
    ;;
  qwen4b_all_val)
    fit_v5 "$QWEN4B_MODEL" "qwen4b" "results/contextpollute_v4_qwen4b/v4_method_bundle.pt"
    eval_v5_split "$QWEN4B_MODEL" "qwen4b" "all" "val1121_v5_all_oof" "$VAL_JSONL" "--use-oof --receipt-threshold 0.50 --margin-over-median 0.0 --max-masked-units 0"
    ;;
  llama8b_ai_ood)
    fit_v5 "$LLAMA8B_MODEL" "llama31_8b" "results/contextpollute_v4_llama31_8b/v4_method_bundle.pt"
    eval_v5_split "$LLAMA8B_MODEL" "llama31_8b" "ai_batch" "ood600_v5_ai" "$OOD_JSONL" "--receipt-threshold 0.55 --margin-over-median 0.08 --max-masked-units 0"
    ;;
  llama8b_all_ood)
    fit_v5 "$LLAMA8B_MODEL" "llama31_8b" "results/contextpollute_v4_llama31_8b/v4_method_bundle.pt"
    eval_v5_split "$LLAMA8B_MODEL" "llama31_8b" "all" "ood600_v5_all" "$OOD_JSONL" "--receipt-threshold 0.55 --margin-over-median 0.08 --max-masked-units 0"
    ;;
  *)
    echo "Unknown phase: $PHASE (use qwen4b_ai_ood | qwen4b_geom_ood | qwen4b_all_ood | qwen4b_ai_val | qwen4b_all_val | llama8b_ai_ood | llama8b_all_ood)"
    exit 1
    ;;
esac
