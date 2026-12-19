#!/usr/bin/env bash
set -euo pipefail
E="$(cd "$(dirname "$0")" && pwd)"
M="${1:-models/Qwen3-1.7B}"
D="${2:-outputs/source_study/$(basename "$M")/pilot}"
P="${PYTHON:-python}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
mkdir -p "$D"
args=(--model "$M" --seed "${SEED:-38437}" --n "${N:-16}" --gap "${GAP:-6}" --mode "${MODE:-copy}")
if [[ "${FULL:-1}" == 1 ]]; then args+=(--exposure --factorial); fi
"$P" "$E/test_source_mechanism.py" "$M"
"$P" "$E/source_mechanism.py" "$D/audit" "${args[@]}" --audit
"$P" "$E/source_mechanism.py" "$D/run" "${args[@]}"
"$P" "$E/source_report.py" "$D/run"
