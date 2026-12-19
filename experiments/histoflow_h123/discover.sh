#!/usr/bin/env bash
set -euo pipefail
E="$(cd "$(dirname "$0")" && pwd)"
M="${1:-models/Qwen3-1.7B}"
D="${2:-outputs/discovery/$(basename "$M")}"
P="${PYTHON:-python}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
mkdir -p "$D"
"$P" "$E/test_discovery.py" "$M"
if [[ "${WRITE:-1}" == "1" ]]; then
  args=(--model "$M" --n "${N:-12}" --seed "${SEED:-58013}" --hops "${HOPS:-0}" --factor "${FACTOR:-2}")
  "$P" "$E/discovery_write.py" "$D/write_audit" "${args[@]}" --audit
  "$P" "$E/discovery_write.py" "$D/write" "${args[@]}"
fi
if [[ "${CARRY:-1}" == "1" ]]; then
  args=(--model "$M" --n "${N:-24}" --seed "${SEED:-19417}")
  "$P" "$E/discovery_carry.py" "$D/carry_audit" "${args[@]}" --audit
  "$P" "$E/discovery_carry.py" "$D/carry" "${args[@]}"
fi
echo "Discovery reports are in $D"
