#!/usr/bin/env bash
# Four independent model replicas; wait for image-only workers to release the same devices.
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:?output directory}
grammar=${2:?xgrammar environment directory}
gpus=(${3:-1} ${4:-2} ${5:-3} ${6:-4})
stage=${7:-all}
render_output=${8:-rendered40-grammar}
if [[ "$stage" != all && "$stage" != render-only ]]; then exit 2; fi
src=evaluation/spatial_crdt_v3_fixed
py=${SPATIAL_V3_PYTHON:-python3}
models=${SPATIAL_V3_MODEL_ROOT:?directory containing the two local Qwen3-VL models}
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONPATH="$grammar"
export TMPDIR="${TMPDIR:-/tmp}"
mkdir -p "$out/logs"

await_pose() {
    local i counts
    for ((i=0; i<300; i++)); do
        counts="$(find "$out/pose-render40/vg" "$out/pose-mario200/vg" -name '*.json' -type f 2>/dev/null | wc -l || true)"
        if [[ "$stage" == render-only && -d "$out/pose-render40/vg" ]]; then
            counts="$(find "$out/pose-render40/vg" -name '*.json' -type f | wc -l)"
            if [[ "$counts" -eq 40 ]]; then return; fi
        fi
        if [[ "$counts" -eq 240 ]]; then
            sleep 4
            return
        fi
        sleep 2
    done
    printf 'Missing VGGT pose records\n' >&2
    return 1
}

hf() {
    local dataset=$1 model=$2 manifest=$3 run=$4
    shift 4
    "$py" scripts/run_spatial_crdt_v3_archive.py --source "$src" --dataset "$dataset" \
      --model "$models/$model" --manifest "$manifest" --output "$out/$run/shard-$shard" \
      --jobs 8 --hf-schema-batch 4 "$@" >"$out/logs/${run}-$shard.log" 2>&1
}

worker() {
    local shard=$1
    export CUDA_VISIBLE_DEVICES="${gpus[$shard]}"
    local used
    used=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.used --format=csv,noheader,nounits)
    if [[ "$used" -gt 500 ]]; then
        printf 'GPU %s is occupied (%s MiB)\n' "$CUDA_VISIBLE_DEVICES" "$used" >&2
        return 1
    fi
    local first=$((10*shard)) last=$((10*(shard+1)))
    local workers_failed=0
    hf rendered_gt Qwen3-VL-8B-Instruct datasets/spatial-crdt-v2-rendered40/rendered_gt_bench.jsonl "$render_output" \
       --start "$first" --end "$last" --schemas discrete_bearing \
       --poses none gt_oracle identity vggt_raw vggt_gated --pose-dir "$out/pose-render40/vg" || workers_failed=1
    if [[ "$stage" == render-only ]]; then return "$workers_failed"; fi
    hf vsibench_multiview Qwen3-VL-4B-Instruct datasets/vsi-patch-pilot-20261201/vsi/samples.jsonl vsi40-grammar \
       --start "$first" --end "$last" --schemas discrete_bearing \
       --modes crdt_raw crdt_audit_only spatial_crdt_full || workers_failed=1
    hf mario Qwen3-VL-8B-Instruct datasets/spatial-crdt-v1-mario200/mario/samples.jsonl mario200-grammar \
       --start "$((shard*50))" --end "$(((shard+1)*50))" --schemas discrete_bearing \
       --poses none vggt_gated --pose-dir "$out/pose-mario200/vg" || workers_failed=1
    return "$workers_failed"
}

await_pose
pids=()
for shard in 0 1 2 3; do
    worker "$shard" &
    pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
done
exit "$failed"
