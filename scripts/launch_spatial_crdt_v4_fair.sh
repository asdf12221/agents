#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${SPATIAL_FAIR_TMP:?Set to the task temporary directory containing grammar-env}"
: "${SPATIAL_FAIR_GPUS:=0 1 2 3}"
: "${SPATIAL_FAIR_CASES:=egoteam-2 egoteam-3 egoteam-4 rendered40}"
: "${SPATIAL_FAIR_PY:=/home/jingyue/icml2027/.venv-vsibench/bin/python}"
: "${SPATIAL_FAIR_MODEL:=/home/jingyue/icml2027/projects/image-token-selector/models/Qwen3-VL-8B-Instruct}"
: "${SPATIAL_FAIR_BASE:=results/spatial-crdt-v4-fair-baselines-20261201}"
: "${SPATIAL_FAIR_SHARD:=shard-0}"
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
export TMPDIR="$SPATIAL_FAIR_TMP"
export PYTHONPATH="$SPATIAL_FAIR_TMP/grammar-env${PYTHONPATH:+:$PYTHONPATH}"
read -ra gpus <<< "$SPATIAL_FAIR_GPUS"
read -ra cases <<< "$SPATIAL_FAIR_CASES"
if (( ${#cases[@]} != ${#gpus[@]} || ${#gpus[@]} < 1 || ${#gpus[@]} > 4 )); then
  echo 'Specify one distinct GPU per case, at most 4' >&2
  exit 2
fi
declare -A used=()
for gpu in "${gpus[@]}"; do
  [[ "$gpu" =~ ^[0-9]+$ && ! "${used[$gpu]:-}" ]] || exit 2
  used[$gpu]=1
done
mkdir -p "$SPATIAL_FAIR_BASE/logs"
pids=()
trap 'for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done' INT TERM
for i in "${!cases[@]}"; do
  case "${cases[i]}" in
    egoteam-[234]) dataset=egoteam; manifest="datasets/spatial-crdt-v4-egoteam-clips/agents-${cases[i]##*-}.jsonl" ;;
    rendered40) dataset=rendered_gt; manifest=datasets/spatial-crdt-v2-rendered40/rendered_gt_bench.jsonl ;;
    *) exit 2 ;;
  esac
  out="$SPATIAL_FAIR_BASE/${cases[i]}/$SPATIAL_FAIR_SHARD"
  [[ ! -e "$out" ]] || exit 2
  selection=(--start "${SPATIAL_FAIR_START:-0}")
  if [[ "${SPATIAL_FAIR_LEGACY_GATE:-0}" == 1 ]]; then selection+=(--legacy-gate); fi
  if [[ -n "${SPATIAL_FAIR_END:-}" ]]; then selection+=(--end "$SPATIAL_FAIR_END"); fi
  CUDA_VISIBLE_DEVICES="${gpus[i]}" "$SPATIAL_FAIR_PY" scripts/run_spatial_crdt_v4_fair.py \
    --dataset "$dataset" --source evaluation/spatial_crdt_v4_step2 --manifest "$manifest" --output "$out" \
    --model "$SPATIAL_FAIR_MODEL" --calibration "$SPATIAL_FAIR_BASE/commcp-qwen-calibration.json" \
    --jobs 6 --hf-schema-batch 2 --schemas discrete_bearing \
    --modes single_view centralized_concat nl_debate crdt_raw lww_overwrite commcp_gate spatial_crdt_full \
    "${selection[@]}" > "$SPATIAL_FAIR_BASE/logs/${cases[i]}-$SPATIAL_FAIR_SHARD.log" 2>&1 &
  pids+=("$!")
done
ret=0
for pid in "${pids[@]}"; do wait "$pid" || ret=1; done
exit "$ret"
