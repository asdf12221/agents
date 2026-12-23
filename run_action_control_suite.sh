#!/usr/bin/env bash
set -euo pipefail
stage=${1:-smoke}
if (( $# )); then shift; fi
models=("$@")
if (( ${#models[@]} == 0 )); then
  models=(models/Qwen3-8B models/Qwen3-4B models/Hermes-3-Llama-3.1-8B models/Qwen3-1.7B)
fi
read -ra studies <<< "${STUDIES:-3 4 5}"
common=(--models "${models[@]}" --stage "$stage" --out "${OUT:-outputs/action_control}" --device "${DEVICE:-cuda}" --studies "${studies[@]}")
if [[ "$stage" == smoke || "${AUDIT_ONLY:-0}" == 1 ]]; then
  "${PYTHON:-python}" run_action_control.py "${common[@]}" --audit
fi
if [[ "${AUDIT_ONLY:-0}" != 1 ]]; then
  "${PYTHON:-python}" run_action_control.py "${common[@]}"
fi
