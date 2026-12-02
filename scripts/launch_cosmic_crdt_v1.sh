#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${COSMIC_WORK:?Set COSMIC_WORK to a task scratch directory}"
export TMPDIR="$COSMIC_WORK" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
p=${COSMIC_PYTHON:-/home/jingyue/icml2027/.venv-vsibench/bin/python}
model=${COSMIC_MODEL:-/home/jingyue/icml2027/projects/image-token-selector/models/Qwen3-VL-8B-Instruct}
output=${COSMIC_OUT:-results/cosmic-crdt-v1-200-20261202}
read -ra gpus <<< "${COSMIC_GPUS:-0 1 2 3}"
(( ${#gpus[@]} >= 1 && ${#gpus[@]} <= 4 )) || exit 2
[[ $(printf '%s\n' "${gpus[@]}" | sort -u | wc -l) == "${#gpus[@]}" ]] || exit 2
mkdir -p "$output/logs"
workers=()
trap 'for pid in "${workers[@]}"; do kill "$pid" 2>/dev/null || true; done' INT TERM
for i in "${!gpus[@]}"; do
  CUDA_VISIBLE_DEVICES=${gpus[i]} "$p" -B -u scripts/run_cosmic_crdt_v1_hf.py --model "$model" \
      --output "$output/shard-$i" --shard "$i" --shards "${#gpus[@]}" "$@" >>"$output/logs/shard-$i.log" 2>&1 &
  workers+=("$!")
done
ret=0
for pid in "${workers[@]}"; do wait "$pid" || ret=1; done
exit "$ret"
