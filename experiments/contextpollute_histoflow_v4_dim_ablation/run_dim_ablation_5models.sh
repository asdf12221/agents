#!/usr/bin/env bash
set -euo pipefail

PYTHON="${PYTHON:-/home/jingyue/icml2027/.envs/commcp/bin/python}"
GPU_ID="${GPU_ID:-4}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

for TAG in qwen1_7b qwen4b qwen8b hermes3_8b llama31_8b; do
  echo "============================================================"
  echo "[HistoFlow v4 Dim Ablation] Running 8 tiers for: ${TAG}"
  echo "============================================================"
  GPU_ID="$GPU_ID" PYTHON="$PYTHON" bash "${SCRIPT_DIR}/run_dim_ablation_one.sh" "$TAG"
done

echo ""
"$PYTHON" "${SCRIPT_DIR}/run_dim_ablation.py" --aggregate-root results \
  | tee "results/histoflow_v4_dim_5model_leaderboard.txt"
