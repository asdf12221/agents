#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
py="${PYTHON:-$HOME/icml2027/.envs/commcp/bin/python}"
root="${RESOURCE_ROOT:-$HOME/icml2027/projects/steering-agent}"
model="${MODEL:-qwen3_1.7b}"
batch="${BATCH:-pilot}"
study="${STUDY:-both}"
dest="${OUT:-outputs/implicit-$model-$batch-$study}"
exec "$py" -m experiments.implicit_history.run \
  --root "$root" --model "$model" --batch "$batch" --study "$study" --out "$dest" "$@"
