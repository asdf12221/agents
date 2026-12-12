#!/usr/bin/env bash
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
py=${PYTHON:-$HOME/icml2027/.envs/commcp/bin/python}
exec "$py" -u "$d/queue_localization.py" "$@"
