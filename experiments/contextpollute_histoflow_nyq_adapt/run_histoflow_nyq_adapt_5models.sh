#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
for TAG in qwen8b qwen4b hermes3_8b qwen1_7b llama31_8b; do
  echo "================================================================================"
  echo "[5-MODEL SWEEP] Running HistoFlow + Nyquist-Adaptive RoPE (Modules #2 & #5): ${TAG}"
  echo "================================================================================"
  bash "${SCRIPT_DIR}/run_histoflow_nyq_adapt_one.sh" "$TAG"
done
