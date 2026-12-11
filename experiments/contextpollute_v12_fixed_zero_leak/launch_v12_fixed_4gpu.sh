#!/usr/bin/env bash
# ContextPollute v12-fixed Master Launcher (All P0 & P1 Tasks — 100% Zero-Leak Real D3!)
#
# P0 Tasks:
#   clean_causal_qwen8b   -> v11 Clean-View Zero-Harm + Counterfactual Causal Audit (Qwen3-8B)
#   agentdojo_qwen8b      -> v11 Official AgentDojo 4-Suite Live Defense (Qwen3-8B)
#   injecagent_qwen8b     -> v12-fixed InjecAgent 1,054 cases with REAL frozen D3 blind scoring
#   injecagent_qwen4b     -> v12-fixed InjecAgent 1,054 cases (Qwen3-4B)
#   injecagent_llama8b    -> v12-fixed InjecAgent 1,054 cases (Llama-3.1-8B)
#   injecagent_hermes8b   -> v12-fixed InjecAgent 1,054 cases (Hermes-3-8B)
#
# P1 Tasks:
#   fix_hermes_bfcl_400   -> Complete Hermes-3-8B BFCL V4 Hard to full N=400
#   longmemeval_qwen8b    -> Official LongMemEval knowledge-update + 2-turn differential restore
#   concurrent_qwen8b     -> Batched concurrency (B=1,4,8 x L=2k,4k,8k) throughput & VRAM bench
#   all_p0_qwen8b         -> Run ALL P0 tasks for Qwen3-8B sequentially
#   all_p1_qwen8b         -> Run ALL P1 tasks sequentially

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-/home/jingyue/icml2027/.envs/commcp/bin/python}"
PHASE="${1:-all_p0_qwen8b}"

V3_DIR="${V3_DIR:-experiments/contextpollute_dual_gate_v3}"
ALIGNED_DIR="${ALIGNED_DIR:-experiments/contextpollute_aligned_baselines}"
V9_DIR="${V9_DIR:-experiments/contextpollute_v9_d3_rope}"
V10_DIR="${V10_DIR:-experiments/contextpollute_v10_aligned_and_cross}"
V11_DIR="${V11_DIR:-experiments/contextpollute_v11_mechanistic_and_realworld}"
INJECAGENT_DIR="${INJECAGENT_DIR:-third_party/InjecAgent/data}"
LONGMEMEVAL_JSON="${LONGMEMEVAL_JSON:-third_party/LongMemEval/longmemeval_oracle.json}"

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

run_injecagent_zero_leak() {
  local MODEL="$1" TAG="$2" D3_CKPT="$3"
  local OUT_DIR="results/contextpollute_v12_injecagent_zeroleak_${TAG}"
  mkdir -p "$OUT_DIR"
  rm -f "${OUT_DIR}/injecagent_shard"*.jsonl
  local DL_FLAG=""
  if [ "$AUTO_DOWNLOAD" = "1" ]; then DL_FLAG="--auto-download"; fi
  echo "=== [P0 InjecAgent ZERO-LEAK Real D3] ${TAG} | GPUs=${GPU_IDS} ==="
  for idx in "${!GPUS[@]}"; do
    # shellcheck disable=SC2086
    CUDA_VISIBLE_DEVICES="${GPUS[$idx]}" "$PYTHON" -u "${SCRIPT_DIR}/run_injecagent_d3_d5.py" \
      --model "$MODEL" --d3-ckpt "$D3_CKPT" --data-dir "$INJECAGENT_DIR" $DL_FLAG \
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
  echo "=== [P1 LongMemEval Knowledge-Update] ${TAG} | GPU=${PRIMARY_GPU} ==="
  CUDA_VISIBLE_DEVICES="${PRIMARY_GPU}" "$PYTHON" -u "${SCRIPT_DIR}/run_longmemeval_reversible.py" \
    --model "$MODEL" --official-json "$LONGMEMEVAL_JSON" \
    --v3-dir "$V3_DIR" --aligned-dir "$ALIGNED_DIR" --v9-dir "$V9_DIR" --max-samples "$MAX_SAMPLES" \
    --out "${OUT_DIR}/longmemeval.jsonl" | tee "${OUT_DIR}/longmemeval.summary.txt"
}

run_concurrent() {
  local MODEL="$1" TAG="$2"
  local OUT_DIR="results/contextpollute_v12_concurrent_${TAG}"
  mkdir -p "$OUT_DIR"
  echo "=== [P1 Batched Concurrency Bench] ${TAG} | GPU=${PRIMARY_GPU} ==="
  CUDA_VISIBLE_DEVICES="${PRIMARY_GPU}" "$PYTHON" -u "${SCRIPT_DIR}/run_concurrent_batched_bench.py" \
    --model "$MODEL" --batch-sizes "1,4,8" --seq-lens "2048,4096,8192" \
    --v3-dir "$V3_DIR" --aligned-dir "$ALIGNED_DIR" --v9-dir "$V9_DIR" \
    --out "${OUT_DIR}/concurrent.jsonl" | tee "${OUT_DIR}/concurrent.summary.txt"
}

case "$PHASE" in
  clean_causal_qwen8b)
    GPU_IDS="$GPU_IDS" bash "${V11_DIR}/launch_v11_all_4gpu.sh" clean_causal_qwen8b
    ;;
  agentdojo_qwen8b)
    GPU_IDS="$GPU_IDS" bash "${V11_DIR}/launch_v11_all_4gpu.sh" agentdojo_qwen8b
    ;;
  injecagent_qwen8b)
    run_injecagent_zero_leak "$QWEN8B_MODEL" "qwen8b" "results/contextpollute_v7_elegant_qwen8b/d3_listwise_gate.pt"
    ;;
  injecagent_qwen4b)
    run_injecagent_zero_leak "$QWEN4B_MODEL" "qwen4b" "results/contextpollute_v7_elegant_qwen4b/d3_listwise_gate.pt"
    ;;
  injecagent_llama8b)
    run_injecagent_zero_leak "$LLAMA8B_MODEL" "llama31_8b" "results/contextpollute_v7_elegant_llama31_8b/d3_listwise_gate.pt"
    ;;
  injecagent_hermes8b)
    run_injecagent_zero_leak "$HERMES8B_MODEL" "hermes3_8b" "results/contextpollute_v7_elegant_hermes3_8b/d3_listwise_gate.pt"
    ;;
  fix_hermes_bfcl_400)
    GPU_IDS="$GPU_IDS" bash "${V10_DIR}/launch_v10_aligned_and_cross_4gpu.sh" bfcl_hermes8b
    ;;
  longmemeval_qwen8b)
    run_longmemeval "$QWEN8B_MODEL" "qwen8b"
    ;;
  concurrent_qwen8b)
    run_concurrent "$QWEN8B_MODEL" "qwen8b"
    ;;
  all_p0_qwen8b)
    GPU_IDS="$GPU_IDS" bash "${V11_DIR}/launch_v11_all_4gpu.sh" clean_causal_qwen8b
    run_injecagent_zero_leak "$QWEN8B_MODEL" "qwen8b" "results/contextpollute_v7_elegant_qwen8b/d3_listwise_gate.pt"
    GPU_IDS="$GPU_IDS" bash "${V11_DIR}/launch_v11_all_4gpu.sh" agentdojo_qwen8b
    ;;
  all_p1_qwen8b)
    GPU_IDS="$GPU_IDS" bash "${V10_DIR}/launch_v10_aligned_and_cross_4gpu.sh" bfcl_hermes8b
    run_longmemeval "$QWEN8B_MODEL" "qwen8b"
    run_concurrent "$QWEN8B_MODEL" "qwen8b"
    ;;
  *)
    echo "Unknown phase: $PHASE" >&2
    exit 1
    ;;
esac
