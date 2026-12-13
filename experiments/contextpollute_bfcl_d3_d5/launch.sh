#!/usr/bin/env bash
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../.."
export BFCL_PYTHON=${BFCL_PYTHON:-$HOME/icml2027/.envs/bfcl_v17/bin/python}
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=""
exec "${PYTHON:-$HOME/icml2027/.envs/commcp/bin/python}" -u "$here/native.py" "$@"
