#!/usr/bin/env bash
# Run on node01 for the current ContextPollute campaign.
set -euo pipefail
cd "${PROJECT_ROOT:-/home/jingyue/icml2027/projects/steering-agent}"
master=logs/run_v13_all_master.sh
master_log=logs/v13_all_master.log
v15=results/contextpollute_v15_qwen8b_campaign
v16=results/contextpollute_v16_qwen8b_campaign
for path in "$master" "$master_log" "$v15/queue_v15.sh" "$v16/queue_v16.sh"; do
    [[ -r "$path" ]] || { echo "Missing campaign file: $path" >&2; exit 1; }
done
exec 9>"$v15/continuation.lock"
flock -x 9

# The active master owns position, band, task and Stages 3–5.
# Restarting it from line one would repeat work and overwrite some outputs.
pid=0
ticks=0
for candidate in $(pgrep -u "$(id -u)" -f '^bash (.*[/])?run_v13_all_master[.]sh$' || true); do
    [[ "$(readlink "/proc/$candidate/cwd" || true)" == "$PWD" ]] || continue
    [[ "$pid" == 0 ]] || { echo "Multiple active campaign masters" >&2; exit 1; }
    pid=$candidate
    ticks=$(awk '{print $22}' "/proc/$pid/stat")
done
if [[ "$pid" == 0 ]] && ! grep -Fq 'ALL STAGES 1-5 COMPLETED' "$master_log"; then
    echo "The master stopped before its completion marker. Inspect $master_log." >&2
    exit 1
fi

ensure_queue() {
    local session=$1 directory=$2
    shift 2
    if [[ -f "$directory/exit.code" ]]; then
        local rc
        rc=$(cat "$directory/exit.code")
        echo "$session exit=$rc"
        [[ "$rc" == 0 ]]
    elif tmux has-session -t "=$session" 2>/dev/null; then
        echo "$session already scheduled"
    elif [[ -f "$directory/campaign.log" ]]; then
        echo "$session stopped without an exit code. Inspect $directory/campaign.log." >&2
        return 1
    else
        tmux new-session -d -s "$session" bash "$@" 9>&-
        echo "$session scheduled"
    fi
}

echo "Master PID: $pid (0 means completion marker found)"
ensure_queue cp_v15_20261212 "$v15" "$v15/queue_v15.sh" "$pid" "$ticks"
ensure_queue cp_v16_20261212 "$v16" "$v16/queue_v16.sh"
tail -n 1 "$master_log"
