#!/usr/bin/env bash
set -euo pipefail
# Once this project has switched to screening, historical launchers cannot dispatch generation.
if [[ -f results/contextpollute_gate_screening_qwen8b/queue.lock ]]; then
    echo "First-stage localization only. See experiments/contextpollute_gate_screening/status.py" >&2
    exit 2
fi
d=$(cd "$(dirname "$0")" && pwd)
py=${PYTHON:-$HOME/icml2027/.envs/commcp/bin/python}
exec "$py" -u "$d/queue_v18.py" "$@"
