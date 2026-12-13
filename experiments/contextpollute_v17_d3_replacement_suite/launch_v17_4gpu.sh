#!/usr/bin/env bash
set -euo pipefail
# Once this project has switched to screening, historical launchers cannot dispatch generation.
if [[ -f results/contextpollute_gate_screening_qwen8b/queue.lock ]]; then
    echo "First-stage localization only. See experiments/contextpollute_gate_screening/status.py" >&2
    exit 2
fi
d=$(cd "$(dirname "$0")" && pwd)
case "${1:-all_qwen8b}" in
    all_qwen8b) stage=all ;;
    ood_qwen8b) stage=ood ;;
    r1_qwen8b) stage=r1 ;;
    r2_qwen8b) stage=r2 ;;
    r3_label_qwen8b) stage=label ;;
    r3_fit_qwen8b) stage=fit ;;
    r3_eval_qwen8b) stage=r3 ;;
    bfcl_mt_qwen8b) stage=bfcl ;;
    *) echo "Unknown v17 stage: $1" >&2; exit 2 ;;
esac
exec bash "$d/run_round.sh" "$stage"
