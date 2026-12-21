#!/usr/bin/env bash
set -euo pipefail
stage=${1:-smoke}
if (( $# )); then shift; fi
case "$stage" in
  smoke|pilot|validate) ;;
  *) echo "usage: bash run_competition_suite.sh [smoke|pilot|validate] [model_dir ...]" >&2; exit 2 ;;
esac
models=("$@")
if (( ${#models[@]} == 0 )); then
  models=(models/Qwen3-8B models/Qwen3-4B models/Hermes-3-Llama-3.1-8B models/Qwen3-1.7B)
fi
common=(--stage "$stage" --out "${OUT:-outputs/competition}" --device "${DEVICE:-cuda}" --models "${models[@]}")
for study in natural source; do
  if [[ "$stage" == smoke ]]; then
    "${PYTHON:-python}" run_competition.py --study "$study" "${common[@]}" --audit
  fi
  "${PYTHON:-python}" run_competition.py --study "$study" "${common[@]}"
done
