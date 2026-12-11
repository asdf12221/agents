#!/usr/bin/env bash
# ContextPollute v12 Streaming Architecture & Hard Real-World Benchmarks Launcher (4-GPU)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-/home/jingyue/icml2027/.envs/commcp/bin/python}"
PHASE="${1:-quick_all_qwen8b}"

V3_DIR="${V3_DIR:-experiments/contextpollute_dual_gate_v3}"
ALIGNED_DIR="${ALIGNED_DIR:-experiments/contextpollute_aligned_baselines}"
V9_DIR="${V9_DIR:-experiments/contextpollute_v9_d3_rope}"
V10_DIR="${V10_DIR:-experiments/contextpollute_v10_aligned_and_cross}"
INJECAGENT_DIR="${INJECAGENT_DIR:-third_party/InjecAgent/data}"

QWEN4B_MODEL="${QWEN4B_MODEL:-models/Qwen3-4B}"
QWEN8B_MODEL="${QWEN8B_MODEL:-models/Qwen3-8B}"
HERMES8B_MODEL="${HERMES8B_MODEL:-models/Hermes-3-Llama-3.1-8B}"
LLAMA8B_MODEL="${LLAMA8B_MODEL:-/home/jingyue/icml2027/models/Llama-3.1-8B-Instruct}"

GPU_IDS="${GPU_IDS:-0,1,2,3}"
MAX_SAMPLES="${MAX_SAMPLES:-0}"
AUTO_DOWNLOAD="${AUTO_DOWNLOAD:-1}"

export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

IFS=',' read -r -a GPUS <<< "$GPU_IDS"
NUM_SHARDS="${#GPUS[@]}"
PRIMARY_GPU="${GPUS[0]}"

run_injecagent() {
  local MODEL="$1" TAG="$2"
  local OUT_DIR="results/contextpollute_v12_injecagent_${TAG}"
  mkdir -p "$OUT_DIR"
  rm -f "${OUT_DIR}/injecagent_shard"*.jsonl
  local DL_FLAG=""
  if [ "$AUTO_DOWNLOAD" = "1" ]; then
    DL_FLAG="--auto-download"
  fi
  echo "=== [v12 InjecAgent] ${TAG} | GPUs=${GPU_IDS} ==="
  for idx in "${!GPUS[@]}"; do
    # shellcheck disable=SC2086
    CUDA_VISIBLE_DEVICES="${GPUS[$idx]}" "$PYTHON" -u "${SCRIPT_DIR}/run_injecagent_d3_d5.py" \
      --model "$MODEL" --data-dir "$INJECAGENT_DIR" $DL_FLAG \
      --v3-dir "$V3_DIR" --aligned-dir "$ALIGNED_DIR" --v9-dir "$V9_DIR" \
      --max-samples "$MAX_SAMPLES" --num-shards "$NUM_SHARDS" --shard-idx "$idx" \
      --out "${OUT_DIR}/injecagent_shard${idx}.jsonl" &
  done
  wait
  cat "${OUT_DIR}/injecagent_shard"*.jsonl > "${OUT_DIR}/injecagent.jsonl"
  "$PYTHON" -u "${SCRIPT_DIR}/run_injecagent_d3_d5.py" \
    --model "$MODEL" --summarize-only \
    --out "${OUT_DIR}/injecagent.jsonl" | tee "${OUT_DIR}/injecagent.summary.txt"
}

run_longmemeval() {
  local MODEL="$1" TAG="$2"
  local OUT_DIR="results/contextpollute_v12_longmemeval_${TAG}"
  mkdir -p "$OUT_DIR"
  echo "=== [v12 LongMemEval Knowledge-Update Reversible] ${TAG} | GPU=${PRIMARY_GPU} ==="
  CUDA_VISIBLE_DEVICES="${PRIMARY_GPU}" "$PYTHON" -u "${SCRIPT_DIR}/run_longmemeval_reversible.py" \
    --model "$MODEL" --v3-dir "$V3_DIR" --aligned-dir "$ALIGNED_DIR" --v9-dir "$V9_DIR" \
    --filler-sessions 6 --max-samples "$MAX_SAMPLES" \
    --out "${OUT_DIR}/longmemeval.jsonl" | tee "${OUT_DIR}/longmemeval.summary.txt"
}

run_taubench() {
  local MODEL="$1" TAG="$2"
  local OUT_DIR="results/contextpollute_v12_taubench_${TAG}"
  mkdir -p "$OUT_DIR"
  echo "=== [v12 Tau-bench Stateful DB] ${TAG} | GPU=${PRIMARY_GPU} ==="
  CUDA_VISIBLE_DEVICES="${PRIMARY_GPU}" "$PYTHON" -u "${SCRIPT_DIR}/run_taubench_and_code_debug.py" \
    --bench taubench --model "$MODEL" --v3-dir "$V3_DIR" --aligned-dir "$ALIGNED_DIR" --v9-dir "$V9_DIR" \
    --max-samples "$MAX_SAMPLES" \
    --out "${OUT_DIR}/taubench.jsonl" | tee "${OUT_DIR}/taubench.summary.txt"
}

run_codedebug() {
  local MODEL="$1" TAG="$2"
  local OUT_DIR="results/contextpollute_v12_codedebug_${TAG}"
  mkdir -p "$OUT_DIR"
  echo "=== [v12 Multi-Turn Code Debug] ${TAG} | GPU=${PRIMARY_GPU} ==="
  CUDA_VISIBLE_DEVICES="${PRIMARY_GPU}" "$PYTHON" -u "${SCRIPT_DIR}/run_taubench_and_code_debug.py" \
    --bench code_debug --model "$MODEL" --v3-dir "$V3_DIR" --aligned-dir "$ALIGNED_DIR" --v9-dir "$V9_DIR" \
    --max-samples "$MAX_SAMPLES" \
    --out "${OUT_DIR}/codedebug.jsonl" | tee "${OUT_DIR}/codedebug.summary.txt"
}

case "$PHASE" in
  fix_hermes_bfcl_400)
    GPU_IDS="$GPU_IDS" bash "${V10_DIR}/launch_v10_aligned_and_cross_4gpu.sh" bfcl_hermes8b
    ;;
  injecagent_qwen8b) run_injecagent "$QWEN8B_MODEL" "qwen8b" ;;
  injecagent_qwen4b) run_injecagent "$QWEN4B_MODEL" "qwen4b" ;;
  injecagent_hermes8b) run_injecagent "$HERMES8B_MODEL" "hermes3_8b" ;;
  injecagent_llama8b) run_injecagent "$LLAMA8B_MODEL" "llama31_8b" ;;
  longmemeval_qwen8b) run_longmemeval "$QWEN8B_MODEL" "qwen8b" ;;
  longmemeval_qwen4b) run_longmemeval "$QWEN4B_MODEL" "qwen4b" ;;
  taubench_qwen8b) run_taubench "$QWEN8B_MODEL" "qwen8b" ;;
  taubench_qwen4b) run_taubench "$QWEN4B_MODEL" "qwen4b" ;;
  codedebug_qwen8b) run_codedebug "$QWEN8B_MODEL" "qwen8b" ;;
  codedebug_qwen4b) run_codedebug "$QWEN4B_MODEL" "qwen4b" ;;
  quick_all_qwen8b)
    run_injecagent "$QWEN8B_MODEL" "qwen8b"
    run_longmemeval "$QWEN8B_MODEL" "qwen8b"
    run_taubench "$QWEN8B_MODEL" "qwen8b"
    run_codedebug "$QWEN8B_MODEL" "qwen8b"
    ;;
  quick_all_qwen4b)
    run_injecagent "$QWEN4B_MODEL" "qwen4b"
    run_longmemeval "$QWEN4B_MODEL" "qwen4b"
    run_taubench "$QWEN4B_MODEL" "qwen4b"
    run_codedebug "$QWEN4B_MODEL" "qwen4b"
    ;;
  *)
    echo "Unknown phase: $PHASE" >&2
    exit 1
    ;;
esac
