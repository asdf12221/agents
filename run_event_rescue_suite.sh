#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
stage="${1:-smoke}"
if (( $# )); then shift; fi
if (( $# == 0 )); then set -- models/Qwen3-1.7B models/Qwen3-4B; fi
for model in "$@"; do
    opts=(--model "$model" --stage "$stage" --out "${OUT:-outputs/event_rescue}" --device "${DEVICE:-cuda}")
    if [[ "${AUDIT_ONLY:-0}" == 1 ]]; then opts+=(--audit); fi
    "${PYTHON:-python}" -u run_event_rescue.py "${opts[@]}"
done
