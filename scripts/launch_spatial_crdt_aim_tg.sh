#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${AIM_TMP:?Set to the task directory with grammar-env}"
: "${AIM_OUT:=results/spatial-crdt-v4-aim-tg-20261201}"
: "${AIM_PY:=/home/jingyue/icml2027/.venv-vsibench/bin/python}"
: "${AIM_MODEL:=/home/jingyue/icml2027/projects/image-token-selector/models/Qwen3-VL-8B-Instruct}"
: "${AIM_GPUS:=0 1 2 3}"
export PYTHONPATH="$AIM_TMP/grammar-env${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 TMPDIR="$AIM_TMP"
read -ra gpus <<< "$AIM_GPUS"
cases=(egoteam-2 egoteam-3 egoteam-4 rendered40)
if [[ -n "${AIM_CASES:-}" ]]; then read -ra cases <<< "$AIM_CASES"; fi
[[ "${#gpus[@]}" -eq "${#cases[@]}" && "${#gpus[@]}" -ge 1 && "${#gpus[@]}" -le 4 ]]
declare -A seen=()
for i in "${!cases[@]}"; do
  gpu="${gpus[i]}"
  [[ "$gpu" =~ ^[0-7]$ && ! "${seen[$gpu]:-}" && ! -e "$AIM_OUT/${cases[i]}" ]]
  seen[$gpu]=1
  case "${cases[i]}" in egoteam-[234]|rendered40) ;; *) exit 2 ;; esac
done
mkdir -p "$AIM_OUT/logs"
pids=()
trap 'for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done' INT TERM
for i in "${!cases[@]}"; do
  case="${cases[i]}"
  if [[ "$case" == rendered40 ]]; then
    dataset=rendered_gt
    manifest=datasets/spatial-crdt-v2-rendered40/rendered_gt_bench.jsonl
  else
    dataset=egoteam
    manifest="datasets/spatial-crdt-v4-egoteam-clips/agents-${case##*-}.jsonl"
  fi
  CUDA_VISIBLE_DEVICES="${gpus[i]}" "$AIM_PY" scripts/run_spatial_crdt_aim_tg.py \
    --source evaluation/spatial_crdt_v4_step2 --dataset "$dataset" --manifest "$manifest" \
    --output "$AIM_OUT/$case" --model "$AIM_MODEL" > "$AIM_OUT/logs/$case.log" 2>&1 &
  pids+=("$!")
done
ret=0
for p in "${pids[@]}"; do wait "$p" || ret=1; done
exit "$ret"
