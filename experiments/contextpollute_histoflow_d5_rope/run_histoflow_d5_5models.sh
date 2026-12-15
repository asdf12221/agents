#!/usr/bin/env bash
set -euo pipefail

# 5-Model Sweep: HistoFlow + Original D5 RoPE (-4096, NO PVM/Nyquist/Reversal)
# Automatically reuses existing v2.1/v2.2 checkpoints for qwen8b / qwen4b (zero retraining!).
# Usage (from repo root):
#   GPU_IDS="4,5,6,7" bash experiments/contextpollute_histoflow_d5_rope/run_histoflow_d5_5models.sh

export PYTHON="${PYTHON:-/home/jingyue/icml2027/.envs/commcp/bin/python}"
export GPU_IDS="${GPU_IDS:-4,5,6,7}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

run_one() {
  local model="$1"
  local tag="$2"
  echo "============================================================"
  echo "[$(date '+%F %T')] START HistoFlow + Original D5 RoPE ${tag} (${model}) on GPUs ${GPU_IDS}"
  echo "============================================================"
  bash "${SCRIPT_DIR}/run_histoflow_d5_one.sh" "${model}" "${tag}"
  echo "[$(date '+%F %T')] DONE HistoFlow + Original D5 RoPE ${tag}"
}

run_one "models/Qwen3-8B" "qwen8b"
run_one "models/Qwen3-4B" "qwen4b"
run_one "models/Hermes-3-Llama-3.1-8B" "hermes3_8b"
run_one "models/Qwen3-1.7B" "qwen1_7b"
run_one "/home/jingyue/icml2027/models/Llama-3.1-8B-Instruct" "llama31_8b"

echo "[$(date '+%F %T')] ALL 5 MODELS HISTOFLOW + ORIGINAL D5 ROPE COMPLETED!"
