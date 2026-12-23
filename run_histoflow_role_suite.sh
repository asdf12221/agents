#!/usr/bin/env bash
set -euo pipefail

# Small-Model-First Validation: defaults strictly to Qwen3-4B and Qwen3-1.7B.
STAGE="${1:-pilot}"
shift || true

PYTHON="${PYTHON:-python3}"
DEVICE="${DEVICE:-cuda}"
OUT="${OUT:-outputs/histoflow_role}"

if [ "$#" -gt 0 ]; then
  MODELS=("$@")
else
  MODELS=(
    "models/Qwen3-4B"
    "models/Qwen3-1.7B"
  )
fi

read -r -a SELECTED <<< "${METHODS:-R T CF I}"
EXTRA=(--methods "${SELECTED[@]}")
if [ "${WIDE_ONLY:-0}" = "1" ]; then
  EXTRA+=(--wide-only)
fi
if [ "${WITH_POS_CONTROL:-1}" = "1" ]; then
  EXTRA+=(--with-pos-control)
fi
if [ "${AUDIT_ONLY:-0}" = "1" ]; then
  EXTRA+=(--audit)
fi

"$PYTHON" run_histoflow_role.py \
  --stage "$STAGE" \
  --device "$DEVICE" \
  --out "$OUT" \
  --models "${MODELS[@]}" \
  "${EXTRA[@]}"
