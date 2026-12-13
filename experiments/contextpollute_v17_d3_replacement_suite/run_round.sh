#!/usr/bin/env bash
# Run from repository root. Use a new OUT_BASE when changing settings.
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
py=${PYTHON:-/home/jingyue/icml2027/.envs/commcp/bin/python}
base=${OUT_BASE:-results/contextpollute_v17_d3_replace}
model=${QWEN8B_MODEL:-models/Qwen3-8B}
export MKL_NUM_THREADS=3 OMP_NUM_THREADS=3 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ids=${GPU_IDS:-0,1,2,3}
read -ra gpu <<< "${ids//,/ }"
n=${#gpu[@]}
mkdir -p "$base"
exec 9>"$base/queue.lock"
flock -n 9 || exit 75
trap 'echo "$(date -Is) exit=$?"' EXIT
workers=()
stop_workers() { for pid in "${workers[@]}"; do kill -TERM "$pid" 2>/dev/null || :; done; exit 130; }
trap stop_workers INT TERM HUP
cap='import sys,torch,runpy; torch.cuda.set_per_process_memory_fraction(0.755,0); sys.argv.pop(0); runpy.run_path(sys.argv[0],run_name="__main__")'
worker() {
    local g=$1
    shift
    while [ "$(nvidia-smi -i "$g" --query-gpu=memory.free --format=csv,noheader,nounits)" -lt 19500 ]; do sleep 45; done
    export CUDA_VISIBLE_DEVICES="$g"
    exec "$py" -c "$cap" "$@"
}
r3="$base/r3_voi_qwen8b"
mkdir -p "$r3"
shards() {
    local dir=$1 script=$2 stage=$3
    shift 3
    mkdir -p "$dir/shards" "$dir/logs"
    echo "$(date -Is) start $stage GPUs=$ids"
    workers=()
    for i in "${!gpu[@]}"; do
        local args=(--num-shards "$n" --shard-idx "$i" --offload-base-kv --model "$model")
        if [[ $stage == label ]]; then
            args+=(--stage label --label-samples "${LABEL_SAMPLES:-200}" --voi-dataset "$dir/shards/label.$i.pt")
        else
            args+=(--resume --max-samples "${MAX_SAMPLES:-0}" --out "$dir/shards/ood600.shard$i.jsonl")
        fi
        worker "${gpu[$i]}" "$script" "${args[@]}" "$@" >>"$dir/logs/$stage.$i.log" 2>&1 &
        workers+=($!)
    done
    local fail=0
    for pid in "${workers[@]}"; do wait "$pid" || fail=1; done
    workers=()
    [[ $fail == 0 ]] || { echo "$stage failed, inspect $dir/logs"; return 1; }
    "$py" "$d/validate_v17.py" "$dir" "$stage" "$n" "${MAX_SAMPLES:-0}" "${LABEL_SAMPLES:-200}"
    echo "$(date -Is) verified $stage"
}
target=${1:-ood}
case "$target" in ood|r1|r2|label|fit|r3|all|bfcl) ;; *) exit 2;; esac
if [[ "$target" =~ ^(ood|all|r1)$ ]]; then shards "$base/r1_lazy_reverse_qwen8b" "$d/run_r1_lazy_reverse_check.py" r1; fi
if [[ "$target" =~ ^(ood|all|r2)$ ]]; then shards "$base/r2_attn_native_qwen8b" "$d/run_r2_attention_native_detector.py" r2; fi
if [[ "$target" =~ ^(ood|all|label)$ ]]; then shards "$r3" "$d/run_r3_voi_counterfactual_gate.py" label; fi
if [[ "$target" =~ ^(ood|all|fit)$ ]]; then
    CUDA_VISIBLE_DEVICES='' "$py" "$d/run_r3_voi_counterfactual_gate.py" --stage fit --voi-dataset "$r3/voi_val_dataset.pt" --voi-ckpt "$r3/voi_gate.pt" | tee "$r3/fit.log"
fi
if [[ "$target" =~ ^(ood|all|r3)$ ]]; then shards "$r3" "$d/run_r3_voi_counterfactual_gate.py" r3 --stage eval --voi-ckpt "$r3/voi_gate.pt"; fi
if [[ "$target" =~ ^(bfcl|all)$ ]]; then bash "$d/bfcl_round.sh"; fi
