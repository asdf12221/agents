#!/usr/bin/env bash
set -euo pipefail
export PYTHON=/home/jingyue/icml2027/.envs/commcp/bin/python
export GPU_IDS="4,5,6,7"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "============================================================"
echo "[$(date '+%F %T')] START v22.5 2x2 Controlled Ablation (Qwen3-8B) on GPUs ${GPU_IDS}"
echo "============================================================"
bash experiments/contextpollute_v22_elegant5/launch_v22_4gpu.sh \
  "models/Qwen3-8B" \
  "results/contextpollute_v22_5_ablation_qwen8b" \
  "v22_5_ablation"
echo "[$(date '+%F %T')] DONE v22.5 2x2 Controlled Ablation (Qwen3-8B)!"
