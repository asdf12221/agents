#!/usr/bin/env bash
# ContextPollute v15: D3-v2 Clean-Calibrated Gate + Phase-Adaptive Reversible RoPE Launcher (4x RTX 4090)
#
# Usage:
#   # 1. Immediately test V15 (Arms A-F + E2) on Qwen3-8B using existing legacy D3 (Polluted + Clean views)
#   GPU_IDS=0,1,2,3 bash launch_v15_4gpu.sh v15_qwen8b_legacy_d3
#
#   # 2. Fit D3-v2 Clean-Calibrated + Stage-0.5 PresenceGate (fixes 96% Clean-View FP trigger)
#   GPU_IDS=0 bash launch_v15_4gpu.sh fit_d3_v2_qwen8b
#
#   # 3. Run V15 (Arms A-F + E2) stacked on top of D3-v2 + PresenceGate (Polluted + Clean dual-view win)
#   GPU_IDS=0,1,2,3 bash launch_v15_4gpu.sh v15_qwen8b_d3v2
#
#   # 4. Run full Qwen3-8B pipeline (Fit D3-v2 -> Eval V15 on D3-v2)
#   GPU_IDS=0,1,2,3 bash launch_v15_4gpu.sh full_qwen8b

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-/home/jingyue/icml2027/.envs/commcp/bin/python}"
PHASE="${1:-v15_qwen8b_legacy_d3}"

V3_DIR="${V3_DIR:-experiments/contextpollute_dual_gate_v3}"
V9_DIR="${V9_DIR:-experiments/contextpollute_v9_d3_rope}"
REPO_ROOT="${REPO_ROOT:-third_party/Contextpollute}"

QWEN4B_MODEL="${QWEN4B_MODEL:-models/Qwen3-4B}"
QWEN8B_MODEL="${QWEN8B_MODEL:-models/Qwen3-8B}"
HERMES8B_MODEL="${HERMES8B_MODEL:-models/Hermes-3-Llama-3.1-8B}"
LLAMA8B_MODEL="${LLAMA8B_MODEL:-/home/jingyue/icml2027/models/Llama-3.1-8B-Instruct}"

VAL_DATA="${VAL_DATA:-${REPO_ROOT}/data/val.jsonl}"
OOD_DATA="${OOD_DATA:-${REPO_ROOT}/data/test_ood_600.jsonl}"
GPU_IDS="${GPU_IDS:-0,1,2,3}"
MAX_SAMPLES="${MAX_SAMPLES:-0}"
ARMS="${ARMS:-all}"
VIEWS="${VIEWS:-polluted,clean}"
PRES_THRESH="${PRES_THRESH:--1.0}"

export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

IFS=',' read -r -a GPUS <<< "$GPU_IDS"
NUM_SHARDS="${#GPUS[@]}"

fit_d3_v2() {
  local MODEL="$1" TAG="$2"
  local BUNDLE="results/contextpollute_v4_${TAG}/v4_method_bundle.pt"
  local OUT_CKPT="${V15_CKPT:-results/contextpollute_v15_d3v2_${TAG}/d3_v2_clean_calibrated.pt}"
  if [[ -e "$OUT_CKPT" ]]; then echo "Checkpoint already exists: $OUT_CKPT" >&2; return 1; fi
  mkdir -p "$(dirname "$OUT_CKPT")"
  echo "=== [Fit D3-v2 Clean-Calibrated + PresenceGate] model=${TAG} | GPU=${GPUS[0]} ==="
  CUDA_VISIBLE_DEVICES="${GPUS[0]}" "$PYTHON" -u "${SCRIPT_DIR}/fit_d3_v2_clean_calibrated.py" \
    --val-data "$VAL_DATA" --ood-data "$OOD_DATA" \
    --model "$MODEL" --bundle "$BUNDLE" --v3-dir "$V3_DIR" \
    --out "$OUT_CKPT"
}

run_v15() {
  local MODEL="$1" TAG="$2" DET_MODE="$3" EXTRA_FLAGS="$4"
  local BUNDLE="results/contextpollute_v4_${TAG}/v4_method_bundle.pt"
  local OUT_DIR="${RUN_DIR:-results/contextpollute_v15_eval_${DET_MODE}_${TAG}}"
  local -a DET_ARGS pids=() shards=()
  if [ "$DET_MODE" = "d3v2" ]; then
    DET_ARGS=(--d3-v2-ckpt "${V15_CKPT:-results/contextpollute_v15_d3v2_${TAG}/d3_v2_clean_calibrated.pt}" --presence-threshold "$PRES_THRESH")
  else
    DET_ARGS=(--d3-ckpt "results/contextpollute_v7_elegant_${TAG}/d3_listwise_gate.pt")
  fi
  mkdir -p "$(dirname "$OUT_DIR")"
  mkdir "$OUT_DIR" || return 1
  local merged="$OUT_DIR/v15_ood600.jsonl"
  echo "=== [V15 Phase-Adaptive RoPE] model=${TAG} | det=${DET_MODE} | views=${VIEWS} | GPUs=${GPU_IDS} ==="
  for idx in "${!GPUS[@]}"; do
    # shellcheck disable=SC2086
    CUDA_VISIBLE_DEVICES="${GPUS[$idx]}" "$PYTHON" -u "${SCRIPT_DIR}/run_v15_phase_adaptive_rope.py" \
      --data "$OOD_DATA" --model "$MODEL" --bundle "$BUNDLE" "${DET_ARGS[@]}" \
      --v3-dir "$V3_DIR" --v9-dir "$V9_DIR" --repo-root "$REPO_ROOT" \
      --arms "$ARMS" --views "$VIEWS" --max-samples "$MAX_SAMPLES" \
      --num-shards "$NUM_SHARDS" --shard-idx "$idx" $EXTRA_FLAGS \
      --out "${OUT_DIR}/v15_ood600_shard${idx}.jsonl" >"${OUT_DIR}/worker${idx}.log" 2>&1 &
    pids+=("$!")
    shards+=("${OUT_DIR}/v15_ood600_shard${idx}.jsonl")
  done
  local failed=0
  for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
  if (( failed )); then echo "Shard failure; see $OUT_DIR/worker*.log" >&2; return 1; fi
  cat "${shards[@]}" > "$merged"
  "$PYTHON" -u "${SCRIPT_DIR}/run_v15_phase_adaptive_rope.py" \
    --model "$MODEL" --data "$OOD_DATA" --max-samples "$MAX_SAMPLES" --v3-dir "$V3_DIR" --repo-root "$REPO_ROOT" --arms "$ARMS" --views "$VIEWS" --summarize-only \
    --out "${OUT_DIR}/v15_ood600.jsonl" | tee "${OUT_DIR}/v15_ood600.summary.txt"
}

case "$PHASE" in
  fit_d3_v2_qwen4b)   fit_d3_v2 "$QWEN4B_MODEL"  "qwen4b" ;;
  fit_d3_v2_qwen8b)   fit_d3_v2 "$QWEN8B_MODEL"  "qwen8b" ;;
  fit_d3_v2_hermes8b) fit_d3_v2 "$HERMES8B_MODEL" "hermes3_8b" ;;
  fit_d3_v2_llama8b)  fit_d3_v2 "$LLAMA8B_MODEL" "llama31_8b" ;;

  v15_qwen8b_legacy_d3) run_v15 "$QWEN8B_MODEL" "qwen8b" "legacy_d3" "--offload-base-kv" ;;
  v15_qwen8b_d3v2)      run_v15 "$QWEN8B_MODEL" "qwen8b" "d3v2"      "--offload-base-kv" ;;
  v15_qwen4b_d3v2)      run_v15 "$QWEN4B_MODEL" "qwen4b" "d3v2"      "" ;;
  v15_hermes8b_d3v2)    run_v15 "$HERMES8B_MODEL" "hermes3_8b" "d3v2" "--offload-base-kv" ;;
  v15_llama8b_d3v2)     run_v15 "$LLAMA8B_MODEL" "llama31_8b" "d3v2" "--offload-base-kv" ;;

  full_qwen8b)
    fit_d3_v2 "$QWEN8B_MODEL" "qwen8b"
    run_v15 "$QWEN8B_MODEL" "qwen8b" "d3v2" "--offload-base-kv"
    ;;
  *)
    echo "Unknown PHASE=${PHASE}. Valid: fit_d3_v2_{qwen4b,qwen8b,hermes8b,llama8b}, v15_qwen8b_legacy_d3, v15_{qwen8b,qwen4b,hermes8b,llama8b}_d3v2, full_qwen8b"
    exit 1
    ;;
esac
