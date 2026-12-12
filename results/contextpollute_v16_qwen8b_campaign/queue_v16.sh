#!/usr/bin/env bash
set -euo pipefail
cd /home/jingyue/icml2027/projects/steering-agent
campaign=results/contextpollute_v16_qwen8b_campaign
prior=results/contextpollute_v15_qwen8b_campaign
exec >>"$campaign/campaign.log" 2>&1
trap 'rc=$?; echo "$(date -Is) exit=$rc"; echo "$rc" > "$campaign/exit.code"' EXIT
echo "$(date -Is) waiting for the v15 campaign to finish"
while tmux has-session -t cp_v15_20261212 2>/dev/null; do sleep 45; done
if [[ -f "$prior/exit.code" ]]; then echo "v15 exit=$(cat "$prior/exit.code")"; fi
while true; do
  ready=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F, '$1 < 4 && $2+0 >= 22000 {n++} END {print n+0}')
  if [[ "$ready" == 4 ]]; then break; fi
  sleep 45
done
export GPU_IDS=0,1,2,3
export OUT_BASE="$campaign/full"
echo "$(date -Is) starting Qwen3-8B P1, P2, P6 and P7"
bash experiments/contextpollute_v16_surgical_rope_suite/launch_v16_4gpu.sh all_qwen8b
