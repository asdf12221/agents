#!/usr/bin/env bash
set -euo pipefail

# P0 Closed-Loop Suite (Module E: E1-E4 Statistical Aggregation + Dual-View Main Table)
# Usage:
#   bash run_p0_closed_loop.sh <records_json> [reference_trigger_method] [out_dir]
PYTHON="${PYTHON:-python3}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

RECORDS_JSON="${1:-}"
REF_METHOD="${2:-A11_DualFlow/orig_d5}"
OUT_DIR="${3:-results/icml_suite_p0_closed_loop}"

if [ -z "${RECORDS_JSON}" ] || [ ! -f "${RECORDS_JSON}" ]; then
  echo "Usage: bash $0 <records_json> [reference_trigger_method=dual_36d] [out_dir=results/icml_suite_p0_closed_loop]"
  exit 1
fi

mkdir -p "${OUT_DIR}"
"${PYTHON}" "${SCRIPT_DIR}/exp_e_closed_loop.py" \
  --records_json "${RECORDS_JSON}" \
  --reference_trigger_method "${REF_METHOD}" \
  --out_dir "${OUT_DIR}" \
  --n_resamples 10000 \
  2>&1 | tee "${OUT_DIR}/module_e_closed_loop.log"

echo "[DONE] Module E (E1-E4) finished -> ${OUT_DIR}"

