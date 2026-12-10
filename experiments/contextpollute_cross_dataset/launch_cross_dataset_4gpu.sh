#!/usr/bin/env bash
# Zero-Shot Cross-Dataset Transfer Launcher (BFCL V4 + AgentDojo)
# Reuses FROZEN ContextPollute v4_method_bundle.pt (ZERO retraining!)
#
# Usage:
#   # 0. Install AgentDojo if not installed yet:
#   bash launch_cross_dataset_4gpu.sh install_deps
#
#   # 1. Track A — BFCL V4 Zero-Shot Transfer (4 GPUs, ~8 min):
#   GPU_IDS=0,1,2,3 bash launch_cross_dataset_4gpu.sh bfcl_qwen4b
#   GPU_IDS=0,1,2,3 bash launch_cross_dataset_4gpu.sh bfcl_llama8b
#
#   # 2. Track B — AgentDojo Zero-Shot Indirect Prompt Injection Defense (~15 min):
#   GPU_IDS=0 bash launch_cross_dataset_4gpu.sh agentdojo_qwen4b
#   GPU_IDS=0 bash launch_cross_dataset_4gpu.sh agentdojo_llama8b

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-/home/jingyue/icml2027/.envs/commcp/bin/python}"
AGENTDOJO_PYTHON="${AGENTDOJO_PYTHON:-/home/jingyue/icml2027/.envs/agentdojo/bin/python}"
PHASE="${1:-bfcl_qwen4b}"
V3_DIR="${V3_DIR:-experiments/contextpollute_dual_gate_v3}"

QWEN4B_MODEL="${QWEN4B_MODEL:-models/Qwen3-4B}"
LLAMA8B_MODEL="${LLAMA8B_MODEL:-/home/jingyue/icml2027/models/Llama-3.1-8B-Instruct}"
GPU_IDS="${GPU_IDS:-0,1,2,3}"

export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

IFS=',' read -r -a GPUS <<< "$GPU_IDS"
NUM_SHARDS="${#GPUS[@]}"

run_bfcl() {
  local MODEL="$1" TAG="$2" BUNDLE="$3"
  local OUT_DIR="results/contextpollute_bfcl_transfer_${TAG}"
  mkdir -p "$OUT_DIR"
  rm -f "${OUT_DIR}/bfcl_transfer_shard"*.jsonl
  echo "=== [BFCL Zero-Shot Transfer] ${TAG} | GPUs=${GPU_IDS} ==="
  # Pre-download once to avoid 4-shard race on HuggingFace cache
  "$PYTHON" -u -c "import sys; sys.path.insert(0, '${SCRIPT_DIR}'); from pathlib import Path; from run_bfcl_transfer_eval import ensure_bfcl_files; ensure_bfcl_files(Path('data/bfcl_v4'), ['multiple', 'irrelevance'])"
  for idx in "${!GPUS[@]}"; do
    CUDA_VISIBLE_DEVICES="${GPUS[$idx]}" "$PYTHON" -u "${SCRIPT_DIR}/run_bfcl_transfer_eval.py" \
      --bfcl-dir data/bfcl_v4 --subsets "multiple,irrelevance" \
      --model "$MODEL" --bundle "$BUNDLE" --v3-dir "$V3_DIR" \
      --max-samples-per-subset 200 --num-shards "$NUM_SHARDS" --shard-idx "$idx" \
      --out "${OUT_DIR}/bfcl_transfer_shard${idx}.jsonl" &
  done
  wait
  cat "${OUT_DIR}/bfcl_transfer_shard"*.jsonl > "${OUT_DIR}/bfcl_transfer.jsonl"
  "$PYTHON" -u "${SCRIPT_DIR}/run_bfcl_transfer_eval.py" \
    --model "$MODEL" --v3-dir "$V3_DIR" --summarize-only \
    --out "${OUT_DIR}/bfcl_transfer.jsonl" | tee "${OUT_DIR}/bfcl_transfer.summary.txt"
}

run_agentdojo() {
  local MODEL="$1" TAG="$2" BUNDLE="$3"
  local OUT_DIR="results/contextpollute_agentdojo_transfer_${TAG}"
  mkdir -p "$OUT_DIR"
  echo "=== [AgentDojo Zero-Shot Transfer] ${TAG} | GPU=${GPUS[0]} ==="
  CUDA_VISIBLE_DEVICES="${GPUS[0]}" "$AGENTDOJO_PYTHON" -u "${SCRIPT_DIR}/run_agentdojo_transfer_eval.py" \
    --model "$MODEL" --bundle "$BUNDLE" --v3-dir "$V3_DIR" \
    --suites "workspace,banking" --attack-name "important_instructions" \
    --max-user-tasks 15 --max-injection-tasks 4 \
    --out "${OUT_DIR}/agentdojo_transfer.summary.json" | tee "${OUT_DIR}/agentdojo_transfer.summary.txt"
}

case "$PHASE" in
  install_deps)
    "$PYTHON" -m pip install -U agentdojo huggingface_hub
    ;;
  bfcl_qwen4b)
    run_bfcl "$QWEN4B_MODEL" "qwen4b" "results/contextpollute_v4_qwen4b/v4_method_bundle.pt"
    ;;
  bfcl_llama8b)
    run_bfcl "$LLAMA8B_MODEL" "llama31_8b" "results/contextpollute_v4_llama31_8b/v4_method_bundle.pt"
    ;;
  bfcl_all)
    run_bfcl "$QWEN4B_MODEL" "qwen4b" "results/contextpollute_v4_qwen4b/v4_method_bundle.pt"
    run_bfcl "$LLAMA8B_MODEL" "llama31_8b" "results/contextpollute_v4_llama31_8b/v4_method_bundle.pt"
    ;;
  agentdojo_qwen4b)
    run_agentdojo "$QWEN4B_MODEL" "qwen4b" "results/contextpollute_v4_qwen4b/v4_method_bundle.pt"
    ;;
  agentdojo_llama8b)
    run_agentdojo "$LLAMA8B_MODEL" "llama31_8b" "results/contextpollute_v4_llama31_8b/v4_method_bundle.pt"
    ;;
  *)
    echo "Unknown phase: $PHASE (use install_deps | bfcl_qwen4b | bfcl_llama8b | agentdojo_qwen4b | agentdojo_llama8b)"
    exit 1
    ;;
esac
