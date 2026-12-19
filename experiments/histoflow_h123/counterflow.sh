#!/usr/bin/env bash
set -euo pipefail
E="$(cd "$(dirname "$0")" && pwd)"
M="${1:-models/Qwen3-1.7B}"
D="${2:-outputs/counterflow/$(basename "$M")/pilot}"
N="${N:-12}"
PYTHON="${PYTHON:-python}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
mkdir -p "$D"
"$PYTHON" "$E/test_counterflow.py" "$M"
"$PYTHON" "$E/binding_data.py" "$D/input.jsonl" --n "$N" --seed "${SEED:-8231}"
"$PYTHON" "$E/binding_screen.py" "$D/input.jsonl" "$D/audit" --model "$M" --audit
"$PYTHON" "$E/binding_screen.py" "$D/input.jsonl" "$D/screen" --model "$M"
"$PYTHON" "$E/cf_trace.py" "$D/screen" "$D/trace"
if [[ ! -f "$D/flow/config.json" ]]; then
  "$PYTHON" "$E/cf_flow.py" "$D/trace" "$D/flow" --steps "${STEPS:-1600}"
fi
"$PYTHON" "$E/cf_report.py" "$D/flow" "$D/reports"
if [[ "${EDIT:-0}" == "1" ]]; then
  "$PYTHON" "$E/cf_edit.py" "$D/flow" "$D/edit" --families "${FAMILIES:-2}" --failures "${FAILURES:-8}" --free
  "$PYTHON" "$E/cf_report.py" "$D/flow" "$D/reports" --edits "$D/edit"
fi
