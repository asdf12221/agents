#!/usr/bin/env bash
# Independent multi-turn evaluation. The first-round screen owns probe training.
set -euo pipefail
umask 077
d=$(cd "$(dirname "$0")" && pwd)
cd "$d/../.."
py=${PYTHON:-$HOME/icml2027/.envs/commcp/bin/python}
export BFCL_PYTHON=${BFCL_PYTHON:-$HOME/icml2027/.envs/bfcl_v17/bin/python}
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec "$py" -u "$d/queue_bfcl_full.py" "$@"
