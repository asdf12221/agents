#!/usr/bin/env bash
set -euo pipefail
E="$(cd "$(dirname "$0")" && pwd)"
M="${1:-models/Qwen3-1.7B}"
D="${2:-outputs/resolution/$(basename "$M")/pilot}"
PYTHON="${PYTHON:-python}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
mkdir -p "$D"
"$PYTHON" "$E/test_resolution.py"
"$PYTHON" "$E/resolution_data.py" --n 24 --seed 731 --out "$D/paired.jsonl"
"$PYTHON" "$E/resolution_run.py" "$D/paired.jsonl" "$D/audit" --model "$M" --audit
"$PYTHON" "$E/resolution_run.py" "$D/paired.jsonl" "$D/run" --model "$M" --h3 4
"$PYTHON" "$E/resolution_analysis.py" "$D/run" --out "$D/report.json" --flow
if [[ -n "${3:-}" ]]; then
  "$PYTHON" "$E/resolution_analysis.py" "$3" --legacy --out "$D/legacy.json"
  "$PYTHON" "$E/resolution_analysis.py" "$D/run" --original "$3" --flow --out "$D/with_original.json"
fi
echo "Pilot complete: $D/report.json"
