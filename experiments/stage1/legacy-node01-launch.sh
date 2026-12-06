#!/usr/bin/env bash
set -euo pipefail
job=$1
project=$2
py=$3
out=$4
download_pid=$5
while [[ ! -f "$job/tw.ready" ]]; do
    if ! kill -0 "$download_pid" 2>/dev/null; then
        echo "The ALFWorld archive download ended before extraction completed"
        printf '1\n' > "$job/run.exit"
        rm -f -- "$job/.active"
        exit 1
    fi
    sleep 5
done
printf 'ALFWorld assets ready at %s\n' "$(date -Is)"
exec bash "$job/run.sh" "$job" "$project" "$py" "$out"
