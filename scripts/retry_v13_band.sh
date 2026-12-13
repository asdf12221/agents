#!/usr/bin/env bash
# Use the same dataset, model, D3 weights and arms as the original four-way audit.
set -euo pipefail
cd "$(dirname "$0")/.."
out=results/contextpollute_v13_attn_audit_qwen8b/band
kit=experiments/contextpollute_rope_mechanism
py="${PYTHON:-/home/jingyue/icml2027/.envs/commcp/bin/python}"
state=logs/v13_band_retry.status
exec 9>logs/v13_band_retry.lock
flock -n 9 || exit 1
mark() { echo "$(date -Is) $*" | tee "$state"; }
trap 'rc=$?; if (( rc )); then mark "补跑失败，检查 logs/v13_band_retry.log"; fi' EXIT
mkdir -p "$out"
validate() {
  "$py" - "$out" "$1" <<'PY'
import json, sys
from pathlib import Path
root, i = Path(sys.argv[1]), int(sys.argv[2])
arms = {"base","full_-4096"} | {f"{a}{j}_-4096" for j in range(8) for a in ("only","omit")}
with (root / f"part-{i:04d}.jsonl").open() as f:
    rows = [json.loads(line) for line in f]
if [r["meta"]["index"] for r in rows] != list(range(i,120,4)) or not all(
    r["experiment"] == "band" and r["meta"]["selector"] == "d3" and
    r["meta"]["weighted"] and set(r["arms"]) == arms for r in rows):
    raise ValueError(f"Invalid band shard {i}")
PY
}
ready() {
  nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits |
    awk -F, '$1+0<4 && $2+0>=22000 {count++} END {exit count!=4}'
}
for attempt in 1 2; do
  pending=()
  for i in 0 1 2 3; do
    if [[ -s "$out/part-000$i.jsonl" ]]; then validate "$i"; else pending+=("$i"); fi
  done
  if (( ! ${#pending[@]} )); then break; fi
  mark "补跑等待 GPU 0–3 空闲"
  until ready; do sleep 30; done
  mark "补跑中，第 $attempt 次，分片 ${pending[*]}"
  backup=$(mktemp -d logs/v13_band_prior.XXXXXXXX)
  pids=()
  for i in "${pending[@]}"; do
    log=logs/v13_attn_band_s$i.log
    for f in "$out/part-000$i.partial" "$out/config-000$i.json" "$log" "$out/report.txt"; do
      if [[ -f "$f" ]]; then mv -- "$f" "$backup/"; fi
    done
    CUDA_VISIBLE_DEVICES="$i" "$py" -u "$kit/run.py" band --out "$out" --model models/Qwen3-8B \
      --cp-root third_party/Contextpollute --data third_party/Contextpollute/data/test_ood_600.jsonl \
      --bundle results/contextpollute_v4_qwen8b/v4_method_bundle.pt \
      --d3-ckpt results/contextpollute_v7_elegant_qwen8b/d3_listwise_gate.pt \
      --shards 4 --shard "$i" --selector d3 --limit 120 --weighted >"$log" 2>&1 &
    pids+=("$!")
  done
  failed=0
  for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
  if (( ! failed )); then break; fi
  if (( attempt == 2 )); then exit 1; fi
done
mark "核验分片并生成报告"
for i in 0 1 2 3; do validate "$i"; done
"$py" -u "$kit/report.py" "$out" --plots >"$out/report.txt" 2>&1
for f in summary.csv paired.csv band_-4096.png; do test -s "$out/$f"; done
mark "已核验 120/120，18 臂，报告已生成"
