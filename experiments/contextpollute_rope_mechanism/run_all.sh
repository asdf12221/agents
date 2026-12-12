#!/usr/bin/env bash
# Run from the repository root. No git commands, API calls, or real tool execution.
set -euo pipefail
D="$(cd "$(dirname "$0")" && pwd)"
cd "$D/../.."
MODEL="${MODEL:-models/Qwen3-8B}"
CP="${CP:-third_party/Contextpollute}"
DATA="${DATA:-$CP/data/test_ood_600.jsonl}"
OUT="${OUT:-$D/runs/$(date +%Y%m%d_%H%M%S)}"
MODE="${1:-smoke}"
extra=()
score=()
pos=()
case "$MODE" in
  smoke)
    extra=(--tiny --device cpu --max-new-tokens 2)
    score=(--selector oracle --limit 1)
    pos=(--limit 1)
    blocks=1
    ;;
  pilot|full)
    n="${LIMIT:-8}"
    blocks="${BLOCKS:-4}"
    if [[ "$MODE" = full ]]; then
      n="${LIMIT:-0}"
      blocks="${BLOCKS:-24}"
    fi
    extra=(--bundle "${BUNDLE:-results/contextpollute_v4_qwen8b/v4_method_bundle.pt}"
           --d3-ckpt "${D3:-results/contextpollute_v7_elegant_qwen8b/d3_listwise_gate.pt}")
    pos=(--selector d3 --limit "$n")
    score=("${pos[@]}" --weighted)
    ;;
  *) echo "Usage: bash $D/run_all.sh smoke|pilot|full" >&2; exit 2 ;;
esac
if [[ -e "$OUT" ]]; then echo "Choose a new OUT directory" >&2; exit 2; fi
mkdir -p "$OUT"
printf '*\n' > "$OUT/.gitignore"
PYTHON="${PYTHON:-/home/jingyue/icml2027/.envs/commcp/bin/python}"
export HF_HUB_OFFLINE=1
"$PYTHON" "$D/test_physics.py"
run_one() {
  local experiment="$1"
  shift
  "$PYTHON" "$D/run.py" "$experiment" --out "$OUT/$experiment" --model "$MODEL" \
    --cp-root "$CP" --data "$DATA" "${extra[@]}" "$@"
  "$PYTHON" "$D/report.py" "$OUT/$experiment" --plots
}
run_one mass "${score[@]}"
run_one heads "${score[@]}" --deltas=-4096,4096
run_one position "${pos[@]}"
run_one band "${score[@]}"
run_one task --repeats "$blocks"
echo "Done: $OUT"
