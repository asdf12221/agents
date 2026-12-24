#!/usr/bin/env bash
set -euo pipefail

# Small-Model-First Validation: defaults strictly to Qwen3-4B and Qwen3-1.7B.
STAGE="${1:-pilot}"
shift || true

PYTHON="${PYTHON:-python3}"
DEVICE="${DEVICE:-cuda}"
OUT="${OUT:-outputs/feedback_dynamics}"
STUDY="${STUDY:-all}"

if [ "$#" -gt 0 ]; then
  MODELS=("$@")
else
  MODELS=(
    "models/Qwen3-4B"
    "models/Qwen3-1.7B"
  )
fi

EXTRA=()
if [ "${AUDIT_ONLY:-0}" = "1" ]; then
  EXTRA+=(--audit)
fi

"$PYTHON" run_feedback_dynamics.py \
  --stage "$STAGE" \
  --study "$STUDY" \
  --device "$DEVICE" \
  --out "$OUT" \
  --models "${MODELS[@]}" \
  "${EXTRA[@]}"
