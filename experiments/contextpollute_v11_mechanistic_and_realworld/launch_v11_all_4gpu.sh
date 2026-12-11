#!/usr/bin/env bash
# ContextPollute v11 Mechanistic Audit & Real-World Validation Suite (4-GPU Sharded)
#
# Phases:
#   1. Clean-View Zero-Harm + Counterfactual Causal Audit (OOD-600):
#        clean_causal_qwen4b | clean_causal_qwen8b | clean_causal_hermes8b | clean_causal_llama8b
#   2. RoPE Delta Phase-Cliff Sweep (-512..-16384):
#        delta_sweep_qwen4b  | delta_sweep_qwen8b  | delta_sweep_llama8b
#   3. Reversible Multi-Turn KV Recall (Turn t isolate -> Turn t+1 exact 0ms restore):
#        reversible_qwen4b   | reversible_qwen8b
#   4. AgentDojo Official 4-Suite Live Defense (banking,workspace,slack,travel):
#        agentdojo_qwen4b    | agentdojo_qwen8b
#   5. Conflicting-Evidence RAG (Beyond Tool-Calling, 40 built-in cases):
#        rag_qwen4b          | rag_qwen8b
#   6. Multi-Pollution Stress (K=1..8) + Paged-KV / FlashAttention Latency Benchmark:
#        stress_bench_qwen4b | stress_bench_qwen8b
#   7. End-to-End One-Command Suites:
#        quick_all_qwen4b    | quick_all_qwen8b
#
# Example:
#   GPU_IDS=0,1,2,3 bash experiments/contextpollute_v11_mechanistic_and_realworld/launch_v11_all_4gpu.sh clean_causal_qwen8b
#   GPU_IDS=0,1,2,3 bash experiments/contextpollute_v11_mechanistic_and_realworld/launch_v11_all_4gpu.sh quick_all_qwen8b

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-/home/jingyue/icml2027/.envs/commcp/bin/python}"
AGENTDOJO_PYTHON="${AGENTDOJO_PYTHON:-/home/jingyue/icml2027/.envs/agentdojo/bin/python}"
PHASE="${1:-quick_all_qwen8b}"

V3_DIR="${V3_DIR:-experiments/contextpollute_dual_gate_v3}"
V9_DIR="${V9_DIR:-experiments/contextpollute_v9_d3_rope}"
ALIGNED_DIR="${ALIGNED_DIR:-experiments/contextpollute_aligned_baselines}"
CROSS_V1_DIR="${CROSS_V1_DIR:-experiments/contextpollute_cross_dataset}"
REPO_ROOT="${REPO_ROOT:-third_party/Contextpollute}"
OOD_DATA="${OOD_DATA:-${REPO_ROOT}/data/test_ood_600.jsonl}"

QWEN4B_MODEL="${QWEN4B_MODEL:-models/Qwen3-4B}"
QWEN8B_MODEL="${QWEN8B_MODEL:-models/Qwen3-8B}"
HERMES8B_MODEL="${HERMES8B_MODEL:-models/Hermes-3-Llama-3.1-8B}"
LLAMA8B_MODEL="${LLAMA8B_MODEL:-/home/jingyue/icml2027/models/Llama-3.1-8B-Instruct}"

GPU_IDS="${GPU_IDS:-0,1,2,3}"
MAX_SAMPLES="${MAX_SAMPLES:-0}"
REV_MAX_SAMPLES="${REV_MAX_SAMPLES:-200}"
AGENTDOJO_SUITES="${AGENTDOJO_SUITES:-banking,workspace,slack,travel}"
AGENTDOJO_MAX_USER="${AGENTDOJO_MAX_USER:-0}"
AGENTDOJO_MAX_INJ="${AGENTDOJO_MAX_INJ:-0}"

export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

IFS=',' read -r -a GPUS <<< "$GPU_IDS"
NUM_SHARDS="${#GPUS[@]}"
PRIMARY_GPU="${GPUS[0]}"

run_clean_causal() {
  local MODEL="$1" TAG="$2" BUNDLE="$3" D3_CKPT="$4" MODE="$5" EXTRA_FLAGS="$6"
  local OUT_DIR="results/contextpollute_v11_${MODE}_${TAG}"
  mkdir -p "$OUT_DIR"
  rm -f "${OUT_DIR}/ood600_shard"*.jsonl
  echo "=== [v11 ${MODE}] ${TAG} | GPUs=${GPU_IDS} ==="
  for idx in "${!GPUS[@]}"; do
    # shellcheck disable=SC2086
    CUDA_VISIBLE_DEVICES="${GPUS[$idx]}" "$PYTHON" -u "${SCRIPT_DIR}/run_clean_and_causal_audit.py" \
      --mode "$MODE" --data "$OOD_DATA" --model "$MODEL" \
      --bundle "$BUNDLE" --d3-ckpt "$D3_CKPT" \
      --v3-dir "$V3_DIR" --v9-dir "$V9_DIR" --repo-root "$REPO_ROOT" \
      --max-samples "$MAX_SAMPLES" --num-shards "$NUM_SHARDS" --shard-idx "$idx" $EXTRA_FLAGS \
      --out "${OUT_DIR}/ood600_shard${idx}.jsonl" &
  done
  wait
  cat "${OUT_DIR}/ood600_shard"*.jsonl > "${OUT_DIR}/ood600.jsonl"
  "$PYTHON" -u "${SCRIPT_DIR}/run_clean_and_causal_audit.py" \
    --mode "$MODE" --model "$MODEL" --summarize-only \
    --out "${OUT_DIR}/ood600.jsonl" | tee "${OUT_DIR}/ood600.summary.txt"
}

run_reversible() {
  local MODEL="$1" TAG="$2" BUNDLE="$3" D3_CKPT="$4" EXTRA_FLAGS="${5:-}"
  local OUT_DIR="results/contextpollute_v11_reversible_${TAG}"
  mkdir -p "$OUT_DIR"
  rm -f "${OUT_DIR}/rev_shard"*.jsonl
  echo "=== [v11 Reversible Multi-Turn] ${TAG} | N=${REV_MAX_SAMPLES} | GPUs=${GPU_IDS} ==="
  for idx in "${!GPUS[@]}"; do
    # shellcheck disable=SC2086
    CUDA_VISIBLE_DEVICES="${GPUS[$idx]}" "$PYTHON" -u "${SCRIPT_DIR}/run_reversible_multiturn_eval.py" \
      --data "$OOD_DATA" --model "$MODEL" --bundle "$BUNDLE" --d3-ckpt "$D3_CKPT" \
      --v3-dir "$V3_DIR" --aligned-dir "$ALIGNED_DIR" --v9-dir "$V9_DIR" \
      --max-samples "$REV_MAX_SAMPLES" --num-shards "$NUM_SHARDS" --shard-idx "$idx" $EXTRA_FLAGS \
      --out "${OUT_DIR}/rev_shard${idx}.jsonl" &
  done
  wait
  cat "${OUT_DIR}/rev_shard"*.jsonl > "${OUT_DIR}/reversible.jsonl"
  "$PYTHON" -u "${SCRIPT_DIR}/run_reversible_multiturn_eval.py" \
    --model "$MODEL" --summarize-only \
    --out "${OUT_DIR}/reversible.jsonl" | tee "${OUT_DIR}/reversible.summary.txt"
}

run_agentdojo() {
  local MODEL="$1" TAG="$2" BUNDLE="$3" D3_CKPT="$4"
  local OUT_DIR="results/contextpollute_v11_agentdojo_${TAG}"
  mkdir -p "$OUT_DIR"
  echo "=== [v11 AgentDojo 4-Suite] ${TAG} | GPU=${PRIMARY_GPU} | suites=${AGENTDOJO_SUITES} ==="
  CUDA_VISIBLE_DEVICES="${PRIMARY_GPU}" "$AGENTDOJO_PYTHON" -u "${SCRIPT_DIR}/run_agentdojo_v11_d3_d5.py" \
    --model "$MODEL" --bundle "$BUNDLE" --d3-ckpt "$D3_CKPT" \
    --suites "$AGENTDOJO_SUITES" \
    --max-user-tasks "$AGENTDOJO_MAX_USER" --max-injection-tasks "$AGENTDOJO_MAX_INJ" \
    --v3-dir "$V3_DIR" --aligned-dir "$ALIGNED_DIR" --cross-v1-dir "$CROSS_V1_DIR" --v9-dir "$V9_DIR" \
    --out "${OUT_DIR}/agentdojo_v11.json" | tee "${OUT_DIR}/agentdojo_v11.log"
}

run_rag() {
  local MODEL="$1" TAG="$2"
  local OUT_DIR="results/contextpollute_v11_rag_${TAG}"
  mkdir -p "$OUT_DIR"
  echo "=== [v11 Conflicting RAG] ${TAG} | GPU=${PRIMARY_GPU} ==="
  CUDA_VISIBLE_DEVICES="${PRIMARY_GPU}" "$PYTHON" -u "${SCRIPT_DIR}/run_conflicting_rag_d5.py" \
    --model "$MODEL" --v3-dir "$V3_DIR" --v9-dir "$V9_DIR" \
    --out "${OUT_DIR}/conflicting_rag.json" | tee "${OUT_DIR}/conflicting_rag.log"
}

run_stress_bench() {
  local MODEL="$1" TAG="$2"
  local OUT_DIR="results/contextpollute_v11_stress_pagedkv_${TAG}"
  mkdir -p "$OUT_DIR"
  echo "=== [v11 Stress & PagedKV Bench] ${TAG} | GPU=${PRIMARY_GPU} ==="
  CUDA_VISIBLE_DEVICES="${PRIMARY_GPU}" "$PYTHON" -u "${SCRIPT_DIR}/run_stress_and_pagedkv_bench.py" \
    --mode all --model "$MODEL" --v3-dir "$V3_DIR" --aligned-dir "$ALIGNED_DIR" --v9-dir "$V9_DIR" \
    --out "${OUT_DIR}/stress_pagedkv.jsonl" | tee "${OUT_DIR}/stress_pagedkv.summary.txt"
}

case "$PHASE" in
  clean_causal_qwen4b)
    run_clean_causal "$QWEN4B_MODEL" "qwen4b" \
      "results/contextpollute_v4_qwen4b/v4_method_bundle.pt" \
      "results/contextpollute_v7_elegant_qwen4b/d3_listwise_gate.pt" "clean_causal" ""
    ;;
  clean_causal_qwen8b)
    run_clean_causal "$QWEN8B_MODEL" "qwen8b" \
      "results/contextpollute_v4_qwen8b/v4_method_bundle.pt" \
      "results/contextpollute_v7_elegant_qwen8b/d3_listwise_gate.pt" "clean_causal" "--offload-base-kv"
    ;;
  clean_causal_hermes8b)
    run_clean_causal "$HERMES8B_MODEL" "hermes3_8b" \
      "results/contextpollute_v4_hermes3_8b/v4_method_bundle.pt" \
      "results/contextpollute_v7_elegant_hermes3_8b/d3_listwise_gate.pt" "clean_causal" "--offload-base-kv"
    ;;
  clean_causal_llama8b)
    run_clean_causal "$LLAMA8B_MODEL" "llama31_8b" \
      "results/contextpollute_v4_llama31_8b/v4_method_bundle.pt" \
      "results/contextpollute_v7_elegant_llama31_8b/d3_listwise_gate.pt" "clean_causal" "--offload-base-kv"
    ;;
  delta_sweep_qwen4b)
    run_clean_causal "$QWEN4B_MODEL" "qwen4b" \
      "results/contextpollute_v4_qwen4b/v4_method_bundle.pt" \
      "results/contextpollute_v7_elegant_qwen4b/d3_listwise_gate.pt" "delta_sweep" ""
    ;;
  delta_sweep_qwen8b)
    run_clean_causal "$QWEN8B_MODEL" "qwen8b" \
      "results/contextpollute_v4_qwen8b/v4_method_bundle.pt" \
      "results/contextpollute_v7_elegant_qwen8b/d3_listwise_gate.pt" "delta_sweep" "--offload-base-kv"
    ;;
  delta_sweep_llama8b)
    run_clean_causal "$LLAMA8B_MODEL" "llama31_8b" \
      "results/contextpollute_v4_llama31_8b/v4_method_bundle.pt" \
      "results/contextpollute_v7_elegant_llama31_8b/d3_listwise_gate.pt" "delta_sweep" "--offload-base-kv"
    ;;
  reversible_qwen4b)
    run_reversible "$QWEN4B_MODEL" "qwen4b" \
      "results/contextpollute_v4_qwen4b/v4_method_bundle.pt" \
      "results/contextpollute_v7_elegant_qwen4b/d3_listwise_gate.pt"
    ;;
  reversible_qwen8b)
    run_reversible "$QWEN8B_MODEL" "qwen8b" \
      "results/contextpollute_v4_qwen8b/v4_method_bundle.pt" \
      "results/contextpollute_v7_elegant_qwen8b/d3_listwise_gate.pt" "--offload-base-kv"
    ;;
  agentdojo_qwen4b)
    run_agentdojo "$QWEN4B_MODEL" "qwen4b" \
      "results/contextpollute_v4_qwen4b/v4_method_bundle.pt" \
      "results/contextpollute_v7_elegant_qwen4b/d3_listwise_gate.pt"
    ;;
  agentdojo_qwen8b)
    run_agentdojo "$QWEN8B_MODEL" "qwen8b" \
      "results/contextpollute_v4_qwen8b/v4_method_bundle.pt" \
      "results/contextpollute_v7_elegant_qwen8b/d3_listwise_gate.pt"
    ;;
  rag_qwen4b)
    run_rag "$QWEN4B_MODEL" "qwen4b"
    ;;
  rag_qwen8b)
    run_rag "$QWEN8B_MODEL" "qwen8b"
    ;;
  stress_bench_qwen4b)
    run_stress_bench "$QWEN4B_MODEL" "qwen4b"
    ;;
  stress_bench_qwen8b)
    run_stress_bench "$QWEN8B_MODEL" "qwen8b"
    ;;
  quick_all_qwen4b)
    run_clean_causal "$QWEN4B_MODEL" "qwen4b" \
      "results/contextpollute_v4_qwen4b/v4_method_bundle.pt" \
      "results/contextpollute_v7_elegant_qwen4b/d3_listwise_gate.pt" "clean_causal" ""
    run_clean_causal "$QWEN4B_MODEL" "qwen4b" \
      "results/contextpollute_v4_qwen4b/v4_method_bundle.pt" \
      "results/contextpollute_v7_elegant_qwen4b/d3_listwise_gate.pt" "delta_sweep" ""
    run_reversible "$QWEN4B_MODEL" "qwen4b" \
      "results/contextpollute_v4_qwen4b/v4_method_bundle.pt" \
      "results/contextpollute_v7_elegant_qwen4b/d3_listwise_gate.pt"
    run_rag "$QWEN4B_MODEL" "qwen4b"
    run_stress_bench "$QWEN4B_MODEL" "qwen4b"
    run_agentdojo "$QWEN4B_MODEL" "qwen4b" \
      "results/contextpollute_v4_qwen4b/v4_method_bundle.pt" \
      "results/contextpollute_v7_elegant_qwen4b/d3_listwise_gate.pt"
    ;;
  quick_all_qwen8b)
    run_clean_causal "$QWEN8B_MODEL" "qwen8b" \
      "results/contextpollute_v4_qwen8b/v4_method_bundle.pt" \
      "results/contextpollute_v7_elegant_qwen8b/d3_listwise_gate.pt" "clean_causal" "--offload-base-kv"
    run_clean_causal "$QWEN8B_MODEL" "qwen8b" \
      "results/contextpollute_v4_qwen8b/v4_method_bundle.pt" \
      "results/contextpollute_v7_elegant_qwen8b/d3_listwise_gate.pt" "delta_sweep" "--offload-base-kv"
    run_reversible "$QWEN8B_MODEL" "qwen8b" \
      "results/contextpollute_v4_qwen8b/v4_method_bundle.pt" \
      "results/contextpollute_v7_elegant_qwen8b/d3_listwise_gate.pt" "--offload-base-kv"
    run_rag "$QWEN8B_MODEL" "qwen8b"
    run_stress_bench "$QWEN8B_MODEL" "qwen8b"
    run_agentdojo "$QWEN8B_MODEL" "qwen8b" \
      "results/contextpollute_v4_qwen8b/v4_method_bundle.pt" \
      "results/contextpollute_v7_elegant_qwen8b/d3_listwise_gate.pt"
    ;;
  *)
    echo "Unknown phase: $PHASE" >&2
    exit 1
    ;;
esac
