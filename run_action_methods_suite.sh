#!/usr/bin/env bash
set -euo pipefail

STAGE="${1:-pilot}"
shift || true

PYTHON="${PYTHON:-python3}"
DEVICE="${DEVICE:-cuda}"
OUT="${OUT:-outputs/action_methods}"
METHODS="${METHODS:-all}"

if [ "$#" -gt 0 ]; then
  MODELS=("$@")
else
  MODELS=(
    "models/Qwen3-8B"
    "models/Qwen3-4B"
    "models/Hermes-3-Llama-3.1-8B"
    "models/Qwen3-1.7B"
  )
fi

EXTRA=()
if [ "${AUDIT_ONLY:-0}" = "1" ]; then
  EXTRA+=(--audit)
fi

# shellcheck disable=SC2086
"$PYTHON" run_action_methods.py \
  --stage "$STAGE" \
  --device "$DEVICE" \
  --out "$OUT" \
  --methods $METHODS \
  --models "${MODELS[@]}" \
  "${EXTRA[@]}"
