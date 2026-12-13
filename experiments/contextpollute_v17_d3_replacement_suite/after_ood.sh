#!/usr/bin/env bash
# Earlier rounds are never started by this script.
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
base=${OUT_BASE:-results/contextpollute_v17_d3_replace}
venv=${BFCL_PYTHON:-$HOME/icml2027/.envs/bfcl_v17/bin/python}
exec 8>"$base/after_ood.lock"
flock -n 8 || exit 75
trap 'echo "$(date -Is) after_ood exit=$?"' EXIT
echo "$(date -Is) waiting for verified v17 OOD results"
while ! flock -n "$base/queue.lock" true; do sleep 45; done
for folder in r1_lazy_reverse_qwen8b r2_attn_native_qwen8b r3_voi_qwen8b; do
    [[ -s "$base/$folder/paired.json" && $(wc -l < "$base/$folder/ood600.jsonl") -eq 1200 ]] || exit 10
done
[[ -s "$base/r3_voi_qwen8b/voi_gate.pt" ]] || exit 11
echo "$(date -Is) testing official BFCL transport"
CUDA_VISIBLE_DEVICES='' "$venv" "$d/test_bfcl_transport.py" >"$base/transport.log" 2>&1
echo "$(date -Is) starting separate one-case GPU pilot"
pilot=$(mktemp -d logs/v17_bfcl_pilot.XXXXXXXX)
echo "$pilot"
BFCL_PILOT=1 OUT_BASE="$pilot" BFCL_BASE_PORT=18190 bash "$d/bfcl_round.sh"
echo "$(date -Is) starting BFCL base + long context, four arms"
bash "$d/run_round.sh" bfcl
