#!/usr/bin/env bash
set -euo pipefail
cd /home/jingyue/icml2027/projects/steering-agent
parent_pid="$1"
parent_start="$2"
run_root=results/contextpollute_v15_qwen8b_campaign
kit=experiments/contextpollute_v15_clean_gate_and_phase_rope
exec >>"$run_root/campaign.log" 2>&1
trap 'rc=$?; echo "$(date -Is) exit=$rc" >> "$run_root/campaign.log"; echo "$rc" > "$run_root/exit.code"' EXIT
echo "$(date -Is) waiting for the existing queue"
while [[ -r "/proc/$parent_pid/stat" ]] && [[ "$(awk '{print $22}' "/proc/$parent_pid/stat" 2>/dev/null)" == "$parent_start" ]]; do
  sleep 45
done
echo "$(date -Is) previous queue exited; checking GPU availability"
while true; do
  ready=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F, '$1 < 4 && $2+0 >= 22000 {n++} END {print n+0}')
  if [[ "$ready" == 4 ]]; then break; fi
  sleep 45
done
export GPU_IDS=0,1,2,3
export V15_CKPT="$run_root/fit/d3_v2_clean_calibrated.pt"
echo "$(date -Is) legacy D3 full evaluation"
RUN_DIR="$run_root/legacy" bash "$kit/launch_v15_4gpu.sh" v15_qwen8b_legacy_d3
echo "$(date -Is) fitting D3-v2"
bash "$kit/launch_v15_4gpu.sh" fit_d3_v2_qwen8b
echo "$(date -Is) D3-v2 full evaluation"
RUN_DIR="$run_root/d3v2" bash "$kit/launch_v15_4gpu.sh" v15_qwen8b_d3v2
echo "$(date -Is) all three GPU phases finished"
