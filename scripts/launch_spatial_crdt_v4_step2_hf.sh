#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
run=${1:?output directory}
task=${2:?task directory}
stage=${3:-all}
read -r -a gpus <<< "${SPATIAL_V4_GPU_IDS:-1 2 3 4}"
[[ ${#gpus[@]} == 4 ]]
[[ $(printf "%s\n" "${gpus[@]}" | sort -u | wc -l) == 4 ]]
src=evaluation/spatial_crdt_v4_step2
py=${SPATIAL_V4_PYTHON:-python3}
models=${SPATIAL_V4_MODEL_ROOT:?set the directory containing the Qwen3-VL model folders}
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export TMPDIR="$task" PYTHONPATH="$task/grammar-env"
mkdir -p "$run/logs"

hf() {
    local dataset=$1 model=$2 manifest=$3 phase=$4
    shift 4
    "$py" scripts/run_spatial_crdt_v4_step2.py --source "$src" --dataset "$dataset" \
      --model "$models/$model" --manifest "$manifest" --output "$run/$phase/shard-$shard" \
      --jobs "${SPATIAL_V4_JOBS:-8}" --hf-schema-batch "${SPATIAL_V4_BATCH:-4}" --schemas discrete_bearing "$@" >"$run/logs/$phase-$shard.log" 2>&1
}
worker() {
    local shard=$1 used
    export CUDA_VISIBLE_DEVICES="${gpus[$shard]}"
    used=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.used --format=csv,noheader,nounits)
    if [[ "$used" -gt ${SPATIAL_V4_MAX_USED_MIB:-1800} || $(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=utilization.gpu --format=csv,noheader,nounits) -gt 10 ]]; then
        printf 'GPU %s busy (%s MiB)\n' "$CUDA_VISIBLE_DEVICES" "$used" >&2
        return 1
    fi
    local first=$((10*shard)) last=$((10*(shard+1)))
    local failed=0
    if [[ "$stage" == all || "$stage" == probes ]]; then
        hf vsibench_multiview Qwen3-VL-4B-Instruct datasets/vsi-patch-pilot-20261201/vsi/samples.jsonl vsi40 \
           --start "$first" --end "$last" --modes single_view crdt_raw crdt_audit_only spatial_crdt_full \
           --variants default no_queries || failed=1
        hf rendered_gt Qwen3-VL-8B-Instruct datasets/spatial-crdt-v2-rendered40/rendered_gt_bench.jsonl rendered40 \
           --start "$first" --end "$last" --poses none gt_oracle \
           --modes single_view centralized_concat crdt_raw crdt_audit_only spatial_crdt_full \
           --variants default no_queries || failed=1
    fi
    if [[ "$stage" == all || "$stage" == mario ]]; then
        hf mario Qwen3-VL-8B-Instruct datasets/spatial-crdt-v1-mario200/mario/samples.jsonl mario200 \
           --start "$((shard*50))" --end "$(((shard+1)*50))" \
           --modes single_view centralized_concat crdt_raw crdt_audit_only spatial_crdt_full \
           --variants default no_queries || failed=1
    fi
    return "$failed"
}
pids=()
for shard in ${SPATIAL_V4_SHARDS:-0 1 2 3}; do worker "$shard" & pids+=("$!"); done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
exit "$failed"
