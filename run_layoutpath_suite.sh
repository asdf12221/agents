#!/usr/bin/env bash
set -euo pipefail
stage=${1:-smoke}
if (( $# )); then shift; fi
case "$stage" in
  smoke|pilot|validate) ;;
  *) echo "usage: bash run_layoutpath_suite.sh [smoke|pilot|validate] [model_dir ...]" >&2; exit 2 ;;
esac
models=("$@")
if (( ${#models[@]} == 0 )); then
  models=(models/Qwen3-8B models/Qwen3-4B models/Hermes-3-Llama-3.1-8B models/Qwen3-1.7B)
fi
out=${OUT:-outputs/layoutpath}
common=(--stage "$stage" --out "$out" --device "${DEVICE:-cuda}" --models "${models[@]}")
if [[ "$stage" == smoke || "${AUDIT_ONLY:-0}" == 1 ]]; then
  "${PYTHON:-python}" run_layoutpath.py "${common[@]}" --audit
fi
if [[ "${AUDIT_ONLY:-0}" != 1 ]]; then
  "${PYTHON:-python}" run_layoutpath.py "${common[@]}"
fi
