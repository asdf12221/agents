#!/usr/bin/env bash
set -euo pipefail
export PYTHON=/home/jingyue/icml2027/.envs/commcp/bin/python
export GPU_IDS="4,5,6,7"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

run_one() {
  local model="$1"
  local tag="$2"
  echo "============================================================"
  echo "[$(date '+%F %T')] START v22.4 pvm_recency_decay ${tag} (${model}) on GPUs ${GPU_IDS}"
  echo "============================================================"
  bash experiments/contextpollute_v22_elegant5/launch_v22_4gpu.sh "${model}" "results/contextpollute_v22_4_pvm_recency_${tag}" "vanilla,pvm_recency_decay"
  echo "[$(date '+%F %T')] DONE v22.4 pvm_recency_decay ${tag}"
}

# qwen8b already completed in results/contextpollute_v22_4_pvm_qwen8b
run_one "models/Qwen3-4B" "qwen4b"
run_one "models/Hermes-3-Llama-3.1-8B" "hermes3_8b"
run_one "models/Qwen3-1.7B" "qwen1_7b"
run_one "/home/jingyue/icml2027/models/Llama-3.1-8B-Instruct" "llama31_8b"

echo "[$(date '+%F %T')] ALL 4 REMAINING MODELS (pvm_recency_decay) COMPLETED!"
