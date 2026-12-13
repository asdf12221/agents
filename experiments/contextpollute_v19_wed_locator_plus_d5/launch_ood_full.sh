#!/usr/bin/env bash
set -euo pipefail
umask 077
d=$(cd "$(dirname "$0")" && pwd)
cd "$d/../.."
py=${PYTHON:-$HOME/icml2027/.envs/commcp/bin/python}
exec "$py" -u "$d/queue_ood_full.py"
