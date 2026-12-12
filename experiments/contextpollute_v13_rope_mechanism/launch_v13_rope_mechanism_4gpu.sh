#!/usr/bin/env bash
# ContextPollute v13: Complete 16-Experiment RoPE Mechanistic Dissection Launcher (4x RTX 4090)
#
# Strictly zero-leakage (reuses frozen `v4_method_bundle.pt` + `d3_listwise_gate.pt`).
# Auto-enables `--offload-base-kv` on 8B models for zero OOM on 24GB RTX 4090s.
#
# Usage:
#   # Quick high-ROI core (Exps 1,2,3,5,6 on Qwen3-8B, ~15-25 min on 4x4090)
#   GPU_IDS=0,1,2,3 bash launch_v13_rope_mechanism_4gpu.sh fast_core_qwen8b
#
#   # Full Part 1 (Exps 1-6), Part 2 (Exps 7-10), Part 3 (Exps 11-16) on Qwen3-8B
#   GPU_IDS=0,1,2,3 bash launch_v13_rope_mechanism_4gpu.sh part1_qwen8b
#   GPU_IDS=0,1,2,3 bash launch_v13_rope_mechanism_4gpu.sh part2_qwen8b
#   GPU_IDS=0,1,2,3 bash launch_v13_rope_mechanism_4gpu.sh part3_qwen8b
#   GPU_IDS=0,1,2,3 bash launch_v13_rope_mechanism_4gpu.sh all_16_qwen8b
#
#   # Exp 9 Cross-Model RoPE Recency Slope & Large-|Delta| Law across all 4 models
#   GPU_IDS=0,1,2,3 bash launch_v13_rope_mechanism_4gpu.sh exp9_cross_model

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-/home/jingyue/icml2027/.envs/commcp/bin/python}"
PHASE="${1:-fast_core_qwen8b}"

V3_DIR="${V3_DIR:-experiments/contextpollute_dual_gate_v3}"
ALIGNED_DIR="${ALIGNED_DIR:-experiments/contextpollute_aligned_baselines}"
V9_DIR="${V9_DIR:-experiments/contextpollute_v9_d3_rope}"
REPO_ROOT="${REPO_ROOT:-third_party/Contextpollute}"

QWEN4B_MODEL="${QWEN4B_MODEL:-models/Qwen3-4B}"
QWEN8B_MODEL="${QWEN8B_MODEL:-models/Qwen3-8B}"
HERMES8B_MODEL="${HERMES8B_MODEL:-models/Hermes-3-Llama-3.1-8B}"
LLAMA8B_MODEL="${LLAMA8B_MODEL:-/home/jingyue/icml2027/models/Llama-3.1-8B-Instruct}"

OOD_DATA="${OOD_DATA:-${REPO_ROOT}/data/test_ood_600.jsonl}"
GPU_IDS="${GPU_IDS:-0,1,2,3}"
MAX_SAMPLES="${MAX_SAMPLES:-200}"

export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

IFS=',' read -r -a GPUS <<< "$GPU_IDS"
NUM_SHARDS="${#GPUS[@]}"

run_part() {
  local SCRIPT="$1" PART_TAG="$2" MODEL="$3" MODEL_TAG="$4" EXPS="$5" EXTRA_FLAGS="$6"
  local BUNDLE="results/contextpollute_v4_${MODEL_TAG}/v4_method_bundle.pt"
  local D3_CKPT="results/contextpollute_v7_elegant_${MODEL_TAG}/d3_listwise_gate.pt"
  local OUT_DIR="results/contextpollute_v13_rope_mech_${MODEL_TAG}"
  mkdir -p "$OUT_DIR"
  rm -f "${OUT_DIR}/${PART_TAG}_shard"*.jsonl
  echo "=== [v13 ${PART_TAG}] model=${MODEL_TAG} | exps=${EXPS} | N=${MAX_SAMPLES} | GPUs=${GPU_IDS} ==="
  for idx in "${!GPUS[@]}"; do
    # shellcheck disable=SC2086
    CUDA_VISIBLE_DEVICES="${GPUS[$idx]}" "$PYTHON" -u "${SCRIPT_DIR}/${SCRIPT}" \
      --data "$OOD_DATA" --model "$MODEL" --bundle "$BUNDLE" --d3-ckpt "$D3_CKPT" \
      --v3-dir "$V3_DIR" --aligned-dir "$ALIGNED_DIR" --v9-dir "$V9_DIR" --repo-root "$REPO_ROOT" \
      --exps "$EXPS" --max-samples "$MAX_SAMPLES" \
      --num-shards "$NUM_SHARDS" --shard-idx "$idx" $EXTRA_FLAGS \
      --out "${OUT_DIR}/${PART_TAG}_shard${idx}.jsonl" &
  done
  wait
  cat "${OUT_DIR}/${PART_TAG}_shard"*.jsonl > "${OUT_DIR}/${PART_TAG}.jsonl"
  "$PYTHON" -u "${SCRIPT_DIR}/${SCRIPT}" \
    --model "$MODEL" --summarize-only \
    --out "${OUT_DIR}/${PART_TAG}.jsonl" | tee "${OUT_DIR}/${PART_TAG}.summary.txt"
}

case "$PHASE" in
  fast_core_qwen8b)
    run_part "run_rope_mech_part1_core.py" "part1_fast" "$QWEN8B_MODEL" "qwen8b" "1,2,3,5,6" "--offload-base-kv"
    ;;
  part1_qwen8b)
    run_part "run_rope_mech_part1_core.py" "part1_exps1_6" "$QWEN8B_MODEL" "qwen8b" "1,2,3,4,5,6" "--offload-base-kv"
    ;;
  part2_qwen8b)
    run_part "run_rope_mech_part2_dynamics.py" "part2_exps7_10" "$QWEN8B_MODEL" "qwen8b" "7,8,9,10" "--offload-base-kv"
    ;;
  part3_qwen8b)
    # Only an explicitly registered parent may insert a missing audit between phases.
    ticket=logs/v13_band_retry.parent
    if [[ "$GPU_IDS" == 0,1,2,3 && -s "$ticket" && -r /proc/$PPID/stat ]] &&
       [[ "$(cat "$ticket")" == "$PPID $(awk '{print $22}' /proc/$PPID/stat)" ]]; then
      bash scripts/retry_v13_band.sh >>logs/v13_band_retry.log 2>&1 ||
        echo "Band retry failed, see logs/v13_band_retry.log. Continuing Part 3." >&2
    fi
    run_part "run_rope_mech_part3_geometry.py" "part3_exps11_16" "$QWEN8B_MODEL" "qwen8b" "11,12,13,14,15,16" "--offload-base-kv"
    ;;
  all_16_qwen8b)
    run_part "run_rope_mech_part1_core.py" "part1_exps1_6" "$QWEN8B_MODEL" "qwen8b" "1,2,3,4,5,6" "--offload-base-kv"
    run_part "run_rope_mech_part2_dynamics.py" "part2_exps7_10" "$QWEN8B_MODEL" "qwen8b" "7,8,9,10" "--offload-base-kv"
    run_part "run_rope_mech_part3_geometry.py" "part3_exps11_16" "$QWEN8B_MODEL" "qwen8b" "11,12,13,14,15,16" "--offload-base-kv"
    ;;
  exp9_cross_model)
    run_part "run_rope_mech_part2_dynamics.py" "exp9_slope" "$QWEN4B_MODEL"   "qwen4b"     "9" ""
    run_part "run_rope_mech_part2_dynamics.py" "exp9_slope" "$QWEN8B_MODEL"   "qwen8b"     "9" "--offload-base-kv"
    run_part "run_rope_mech_part2_dynamics.py" "exp9_slope" "$HERMES8B_MODEL" "hermes3_8b" "9" "--offload-base-kv"
    run_part "run_rope_mech_part2_dynamics.py" "exp9_slope" "$LLAMA8B_MODEL"  "llama31_8b" "9" "--offload-base-kv"
    ;;
  part1_llama8b)
    run_part "run_rope_mech_part1_core.py" "part1_exps1_6" "$LLAMA8B_MODEL" "llama31_8b" "1,2,3,4,5,6" "--offload-base-kv"
    ;;
  *)
    echo "Unknown PHASE=${PHASE}. Valid: fast_core_qwen8b, part1_qwen8b, part2_qwen8b, part3_qwen8b, all_16_qwen8b, exp9_cross_model, part1_llama8b"
    exit 1
    ;;
esac
