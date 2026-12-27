#!/usr/bin/env bash
# On node01: E56_WORK=/.../outputs/e56 OUT=/.../followup train-run bash run_e56_followup.sh
set -euo pipefail
cd "$(dirname "$0")"
py="${PYTHON:-$HOME/icml2027/.envs/commcp/bin/python}"
root="${RESOURCE_ROOT:-$HOME/icml2027/projects/steering-agent}"
work="${E56_WORK:?Point E56_WORK to the completed E56 workspace}"
out="${OUT:-outputs/e56_followup}"
[[ -f "$work/results/qwen3_1.7b-pilot-s42/complete.json" ]] || { echo "Missing pilot"; exit 2; }
mkdir -p "$out"
exec 9>"$out/.lock"
flock -n 9 || { echo "Output already in use"; exit 2; }
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
tmp="$(mktemp -d /tmp/codex-icml2027-e56study-XXXXXXXX)"
export TMPDIR="$tmp"
touch "$tmp/.active"
trap 'unlink "$tmp/.active"' EXIT
stages=("$@")
if (( $# == 0 )); then
  stages=(smoke smoke-shift fresh check shift stress extra pilot)
fi
echo "Queue ${stages[*]}"
failed=()
for phase in "${stages[@]}"; do
  tries=0
  while true; do
    card="${CUDA_VISIBLE_DEVICES:-}"
    if [[ -z "$card" ]]; then
      # Use UUID rather than assume CUDA index order. Do not alter any existing job.
      card=$(nvidia-smi --query-gpu=uuid,memory.free,utilization.gpu --format=csv,noheader,nounits |
        tr -d ',' | awk '$2>=9800 {print $1,$2,$3}' | sort -k3,3n -k2,2nr | awk 'NR==1{print $1}')
      if [[ -z "$card" ]]; then
        echo "$(date -Is) $phase waiting for 9800 MiB free"
        sleep 60
        continue
      fi
    fi
    echo "$(date -Is) $phase gpu=$card attempt=$((tries+1))"
    if CUDA_VISIBLE_DEVICES="$card" "$py" -B -m experiments.e56_followup.run \
        --stage "$phase" --work "$work" --root "$root" --out "$out/study"; then
      break
    else
      status=$?
    fi
    if (( status!=75 || tries>=4 )); then
      echo "$(date -Is) aborted $phase code=$status"
      # Only keep going for independent studies. Smoke, resource and main
      # cohort failures must remain fatal. Never report a partial queue as OK.
      case "$phase:$status" in
        shift:1|stress:1|extra:1|pilot:1) failed+=("$phase"); break ;;
        *) exit "$status" ;;
      esac
    fi
    tries=$((tries+1))
    echo "$(date -Is) $phase memory pressure, retry in 90s"
    sleep 90
  done
done
if (( ${#failed[@]} )); then
  echo "$(date -Is) incomplete stages: ${failed[*]}"
  exit 1
fi
echo "$(date -Is) finished ${stages[*]}"
