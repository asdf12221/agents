#!/usr/bin/env bash
set -euo pipefail

# Small-Model-First Validation: defaults strictly to Qwen3-4B and Qwen3-1.7B.
STAGE="${1:-pilot}"
shift || true

PYTHON="${PYTHON:-python3}"
DEVICE="${DEVICE:-cuda}"
OUT="${OUT:-outputs/action_methods_v2}"
METHODS="${METHODS:-all}"

if [ "$#" -gt 0 ]; then
  MODELS=("$@")
else
  MODELS=(
    "models/Qwen3-4B"
    "models/Qwen3-1.7B"
  )
fi

EXTRA=()
if [ "${ALPHA_SWEEP:-0}" = "1" ]; then
  EXTRA+=(--alpha-sweep)
fi
if [ "${AUDIT_ONLY:-0}" = "1" ]; then
  EXTRA+=(--audit)
fi

# shellcheck disable=SC2086
"$PYTHON" run_action_methods_v2.py \
  --stage "$STAGE" \
  --device "$DEVICE" \
  --out "$OUT" \
  --methods $METHODS \
  --models "${MODELS[@]}" \
  "${EXTRA[@]}"
