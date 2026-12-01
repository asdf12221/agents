#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${SPATIAL_AUDIT_TMP:?Set task temp dir containing grammar-env and logs}"
: "${SPATIAL_AUDIT_PHASE:?Set to replay, expansion, or domain-gate}"
: "${SPATIAL_AUDIT_BASE:=results/spatial-crdt-v4-protocol-audit-20261201}"
: "${SPATIAL_AUDIT_OLD:=results/spatial-crdt-v4-fair-baselines-20261201}"
: "${SPATIAL_AUDIT_PY:=/home/jingyue/icml2027/.venv-vsibench/bin/python}"
: "${SPATIAL_AUDIT_MODEL:=/home/jingyue/icml2027/projects/image-token-selector/models/Qwen3-VL-8B-Instruct}"
: "${SPATIAL_AUDIT_GPUS:=0 1 2 3}"
read -ra gpus <<< "$SPATIAL_AUDIT_GPUS"
if (( ${#gpus[@]} != 4 )); then exit 2; fi
declare -A used=()
for gpu in "${gpus[@]}"; do
  [[ "$gpu" =~ ^[0-9]+$ && ! "${used[$gpu]:-}" ]] || exit 2
  used[$gpu]=1
done
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
export TMPDIR="$SPATIAL_AUDIT_TMP"
export PYTHONPATH="$SPATIAL_AUDIT_TMP/grammar-env${PYTHONPATH:+:$PYTHONPATH}"
cal=commcp-logodds-calibration.json
if [[ "$SPATIAL_AUDIT_PHASE" == domain-gate ]]; then cal=commcp-egoteam-dev-calibration.json; fi
common=(--source evaluation/spatial_crdt_v4_step2 --model "$SPATIAL_AUDIT_MODEL"
        --calibration "$SPATIAL_AUDIT_BASE/$cal"
        --jobs 6 --hf-schema-batch 2 --schemas discrete_bearing)
modes=(crdt_raw lww_overwrite lww_reverse crdt_raw_reverse commcp_gate crdt_audit_only spatial_crdt_strict)
pids=()
trap 'for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done' INT TERM
for i in 0 1 2 3; do
  opts=()
  wait_for=
  case "$SPATIAL_AUDIT_PHASE" in
    replay)
      cases=(egoteam-2 egoteam-3 egoteam-4 rendered40)
      case_name="${cases[i]}"
      dataset=egoteam
      manifest="datasets/spatial-crdt-v4-egoteam-clips/agents-${case_name##*-}.jsonl"
      if [[ "$case_name" == rendered40 ]]; then
        dataset=rendered_gt
        manifest=datasets/spatial-crdt-v2-rendered40/rendered_gt_bench.jsonl
      fi
      opts+=(--round0-replay "$SPATIAL_AUDIT_OLD/$case_name/shard-0")
      ;;
    expansion|domain-gate)
      dataset=egoteam
      : "${SPATIAL_AUDIT_EXPANSION:=datasets/spatial-crdt-v4-egoteam-audit-expansion}"
      manifest="$SPATIAL_AUDIT_EXPANSION/agents-4.jsonl"
      case_name=egoteam-4-shard-$i
      opts+=(--start "$((8*i))" --end "$((8*(i+1)))")
      if [[ "$SPATIAL_AUDIT_PHASE" == domain-gate ]]; then
        parent="$SPATIAL_AUDIT_BASE/expansion/$case_name"
        wait_for="$parent/done.json"
        opts+=(--round0-replay "$parent")
      elif [[ "${SPATIAL_AUDIT_AFTER_REPLAY:-0}" == 1 ]]; then
        previous=(egoteam-2 egoteam-3 egoteam-4 rendered40)
        wait_for="$SPATIAL_AUDIT_BASE/replay/${previous[i]}/done.json"
      fi
      ;;
    *) exit 2 ;;
  esac
  out="$SPATIAL_AUDIT_BASE/$SPATIAL_AUDIT_PHASE/$case_name"
  run_modes=("${modes[@]}")
  if [[ "$SPATIAL_AUDIT_PHASE" == expansion ]]; then run_modes+=(spatial_crdt_full); fi
  if [[ "$SPATIAL_AUDIT_PHASE" == domain-gate ]]; then run_modes=(crdt_raw commcp_gate); fi
  (
    if [[ -n "$wait_for" ]]; then
      for ((try=0; try<180; try++)); do
        [[ -s "$wait_for" ]] && break
        sleep 5
      done
      [[ -s "$wait_for" ]] || exit 3
    fi
    exec env CUDA_VISIBLE_DEVICES="${gpus[i]}" "$SPATIAL_AUDIT_PY" scripts/run_spatial_crdt_v4_fair.py "${common[@]}" \
    --dataset "$dataset" --manifest "$manifest" --output "$out" "${opts[@]}" \
    --modes "${run_modes[@]}"
  ) > "$SPATIAL_AUDIT_TMP/logs/$SPATIAL_AUDIT_PHASE-$case_name.log" 2>&1 &
  pids+=("$!")
done
ret=0
for pid in "${pids[@]}"; do wait "$pid" || ret=1; done
exit "$ret"
