#!/usr/bin/env bash
set -euo pipefail
E="$(cd "$(dirname "$0")" && pwd)"
M="${1:-models/Qwen3-1.7B}"
D="${2:-outputs/resolution/$(basename "$M")/pilot}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
mkdir -p "$D"
python "$E/test_resolution.py"
python "$E/resolution_data.py" --n 24 --seed 731 --out "$D/paired.jsonl"
python "$E/resolution_run.py" "$D/paired.jsonl" "$D/audit" --model "$M" --audit
python "$E/resolution_run.py" "$D/paired.jsonl" "$D/run" --model "$M" --h3 4
python "$E/resolution_analysis.py" "$D/run" --out "$D/report.json" --flow
if [[ -n "${3:-}" ]]; then
  python "$E/resolution_analysis.py" "$3" --legacy --out "$D/legacy.json"
  python "$E/resolution_analysis.py" "$D/run" --original "$3" --flow --out "$D/with_original.json"
fi
echo "Pilot complete: $D/report.json"
