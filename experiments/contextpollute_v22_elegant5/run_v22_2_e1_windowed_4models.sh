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
  echo "[$(date '+%F %T')] START v22.2 e1_nyquist_windowed ${tag} (${model}) on GPUs ${GPU_IDS}"
  echo "============================================================"
  bash experiments/contextpollute_v22_elegant5/launch_v22_4gpu.sh "${model}" "results/contextpollute_v22_2_e1_windowed_${tag}" "vanilla,e1_nyquist_windowed"
  echo "[$(date '+%F %T')] DONE v22.2 e1_nyquist_windowed ${tag}"
}

# qwen8b already completed in results/contextpollute_v22_2_elegant5_qwen8b
run_one "models/Qwen3-4B" "qwen4b"
run_one "models/Hermes-3-Llama-3.1-8B" "hermes3_8b"
run_one "models/Qwen3-1.7B" "qwen1_7b"
run_one "/home/jingyue/icml2027/models/Llama-3.1-8B-Instruct" "llama31_8b"

echo "[$(date '+%F %T')] ALL 4 REMAINING MODELS (e1_nyquist_windowed) COMPLETED!"
