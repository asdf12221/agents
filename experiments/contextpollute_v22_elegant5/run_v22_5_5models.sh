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
  echo "[$(date '+%F %T')] START v22.5 Ablation ${tag} (${model}) on GPUs ${GPU_IDS}"
  echo "============================================================"
  bash experiments/contextpollute_v22_elegant5/launch_v22_4gpu.sh "${model}" "results/contextpollute_v22_5_ablation_${tag}" "v22_5_ablation"
  echo "[$(date '+%F %T')] DONE v22.5 Ablation ${tag}"
}

run_one "models/Qwen3-8B" "qwen8b"
run_one "models/Qwen3-4B" "qwen4b"
run_one "models/Hermes-3-Llama-3.1-8B" "hermes3_8b"
run_one "models/Qwen3-1.7B" "qwen1_7b"
run_one "/home/jingyue/icml2027/models/Llama-3.1-8B-Instruct" "llama31_8b"

echo "[$(date '+%F %T')] ALL 5 MODELS V22.5 ABLATION COMPLETED!"
