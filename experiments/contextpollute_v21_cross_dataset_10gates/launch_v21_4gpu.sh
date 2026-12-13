#!/usr/bin/env bash
set -euo pipefail
umask 077
d=$(cd "$(dirname "$0")" && pwd)
cd "$d/../.."
py=${PYTHON:-$HOME/icml2027/.envs/commcp/bin/python}
export BFCL_PYTHON=${BFCL_PYTHON:-$HOME/icml2027/.envs/bfcl_v17/bin/python}
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
case "${1:-all}" in
  all) stage=all ;;
  ood600_both|ood) stage=ood ;;
  bfcl_selected|mt) stage=mt ;;
  *) echo "Use all, ood or mt" >&2; exit 2 ;;
esac
if [[ "$stage" != ood && -f results/contextpollute_v21_joint/early_stop/length_hold/snapshot.json ]]; then
  # A confirmed native length stop is never a reason to rerun Qwen4B.
  exec "$py" -u "$d/recovery/length_hold.py" resume
fi
exec "$py" -u "$d/queue_joint.py" "$stage"
