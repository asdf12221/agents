#!/usr/bin/env bash
set -euo pipefail
stage="${1:-pilot}"
shift || true
if (( $# == 0 )); then
  set -- models/Qwen3-1.7B models/Qwen3-4B
fi
extra=()
if [[ "${AUDIT_ONLY:-0}" == 1 ]]; then extra+=(--audit); fi
if [[ "${GAIN_FLOW:-1}" == 1 ]]; then extra+=(--gain-flow); fi
for model in "$@"; do
  "${PYTHON:-python3}" run_histoflow_t.py --stage "$stage" --model "$model" \
    --reference "${REFERENCE:-action}" --datasets action four snapshot \
    --out "${OUT:-outputs/histoflow_t}" --device "${DEVICE:-cuda}" \
    --epochs "${EPOCHS:-60}" --delta "${DELTA:-0.1}" --verify "${VERIFY:-8}" \
    --cnf-steps "${CNF_STEPS:-0}" "${extra[@]}"
done
