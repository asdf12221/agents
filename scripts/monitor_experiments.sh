#!/usr/bin/env bash
# Read-only monitor for the node01 ContextPollute queue.
set -eu
cd "${PROJECT_ROOT:-/home/jingyue/icml2027/projects/steering-agent}"
log=logs/v13_all_master.log
[[ -r "$log" ]] || { echo "找不到 $PWD/$log" >&2; exit 1; }
shopt -s nullglob

snapshot() {
    local master_state=离线 pid stage plan target n i last part dir total finished audit_status='' flag
    for pid in $(pgrep -u "$(id -u)" -f '^bash (.*[/])?run_v13_all_master[.]sh$' || true); do
        if [[ "$(readlink "/proc/$pid/cwd" || true)" == "$PWD" ]]; then master_state="在线 PID=$pid"; fi
    done
    if grep -Fq 'ALL STAGES 1-5 COMPLETED' "$log"; then master_state='已写入结束标记'; fi
    printf '\n%s  %s  主队列%s\n' "$(date '+%F %T %Z')" "$(hostname -s)" "$master_state"
    tail -n 1 "$log"
    for stage in 2 3 4 5; do
        if grep -Eq "STAGE $stage DONE|STAGE $((stage+1)):|ALL STAGES 1-5 COMPLETED" "$log"; then last='已结束（主日志）'
        elif grep -Fq "STAGE $stage:" "$log"; then last="已进入，主队列$master_state"
        else last='等待'; fi
        if [[ "$stage" == 2 ]]; then audit_status=$last; continue; fi
        printf '  Stage %d  %s\n' "$stage" "$last"
    done
    for plan in mass heads position band task; do
        case "$plan" in mass) target=200;; heads) target=100;; position|band) target=120;; task) target=656;; esac
        dir="results/contextpollute_v13_attn_audit_qwen8b/$plan"
        total=0; finished=0
        for i in 0 1 2 3; do
            printf -v part '%s/part-%04d.jsonl' "$dir" "$i"
            n=0
            if [[ -f "$part" ]]; then
                finished=$((finished + 1))
                n=$(wc -l < "$part")
            elif [[ -f "${part%.jsonl}.partial" ]]; then
                last=$(tail -n 8 "logs/v13_attn_${plan}_s$i.log" 2>/dev/null | awk -v p="$plan" '$1==p && $3~/^[0-9]+$/ {n=$3} END{print n}')
                if [[ -n "$last" ]]; then n=$last
                elif [[ -e "${part%.jsonl}.partial" ]]; then n=$(wc -l < "${part%.jsonl}.partial" || echo 0); fi
            fi
            total=$((total+n))
        done
        flag=''
        if (( total != target || finished != 4 )) || [[ ! -s "$dir/summary.csv" || ! -s "$dir/paired.csv" ]]; then
            if [[ "$audit_status" == 已结束* || "$audit_status" == 未完成* ]]; then
                audit_status='未完成，分片或报告不全'
                flag='需核验'
            fi
            if grep -qiE 'out of memory' logs/v13_attn_${plan}_s[0-3].log 2>/dev/null; then flag='显存不足'; fi
        fi
        printf '  %-9s %3d/%d  已收尾分片 %d/4 %s\n' "$plan" "$total" "$target" "$finished" "$flag"
        if [[ "$plan" == band && -s logs/v13_band_retry.status ]]; then
            tail -1 logs/v13_band_retry.status
        fi
    done
    printf '  Stage 2  %s\n' "$audit_status"
    python3 scripts/backfill_experiments.py
}

case "${1:-}" in
    '') snapshot ;;
    --watch)
        seconds=${2:-30}
        [[ "$seconds" =~ ^[1-9][0-9]*$ ]] || { echo '刷新间隔需要正整数秒' >&2; exit 2; }
        while true; do
            if [[ -t 1 ]]; then printf '\033[H\033[2J'; fi
            snapshot
            sleep "$seconds"
        done ;;
    *) echo "用法: $0 [--watch [秒数]]" >&2; exit 2 ;;
esac
