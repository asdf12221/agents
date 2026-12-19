#!/usr/bin/env bash
set -euo pipefail
E="$(cd "$(dirname "$0")" && pwd)"
M="${1:-models/Qwen3-1.7B}"
D="${2:-outputs/counterflow/$(basename "$M")/pilot}"
P="${PYTHON:-python}"
F="${FAMILIES:-2}"
K="${FAILURES:-8}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
"$P" "$E/test_deep.py" "$M"
if [[ ! -f "$D/flow/config.json" ]]; then
  EDIT=0 bash "$E/counterflow.sh" "$M" "$D"
fi
"$P" -c 'import json,sys; assert json.load(open(sys.argv[1]))["manifest"]["model"]==sys.argv[2], "model differs from original cache"' "$D/flow/config.json" "$M"
"$P" "$E/cf_report.py" "$D/flow" "$D/reports"
if [[ "${GRID:-1}" == 1 ]]; then
  "$P" "$E/deep_grid.py" "$D/flow" "$D/grid" --steps "${GRID_STEPS:-2000}"
fi
extras=()
if [[ "${CASES:-1}" == 1 ]]; then
  "$P" "$E/deep_cases.py" "$D/flow" "$D/cases" --families "$F" --failures "$K"
  extras+=(--cases "$D/cases")
fi
if [[ "${EDIT:-1}" == 1 ]]; then
  "$P" "$E/cf_edit.py" "$D/flow" "$D/edit" --families "$F" --failures "$K" --free
  "$P" "$E/cf_report.py" "$D/flow" "$D/reports" --edits "$D/edit"
  extras+=(--edit "$D/edit")
fi
if (( ${#extras[@]} )); then
  "$P" "$E/deep_report.py" "$D/flow" "$D/reports" "${extras[@]}"
fi
echo "Done $D/reports and enabled modules"
