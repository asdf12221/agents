#!/usr/bin/env bash
# From the repository root, using cached features. The model list is space separated.
set -euo pipefail
py="${PY:-python3}"
cache_root="${CACHE_ROOT:-outputs/histoflow_four}"
out="${OUT:-outputs/h1_pair}"
device="${FLOW_DEVICE:-cpu}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}" PYTHONUNBUFFERED=1
read -r -a models <<< "${MODELS:-Qwen3-4B Qwen3-1.7B}"
read -r -a seeds <<< "${SEEDS:-42 43 44}"
read -r -a datasets <<< "${DATASETS:-cp inj}"
opts=(--device "$device" --epochs "${EPOCHS:-140}" --seeds "${seeds[@]}" --bootstrap "${BOOTSTRAP:-4000}")
case "${MODE:-controls}" in
    controls) opts+=(--controls) ;;
    factors) opts+=(--factors) ;;
    basic) ;;
    *) echo "MODE must be basic, controls, or factors" >&2; exit 2 ;;
esac
for model in "${models[@]}"; do
    for dataset in "${datasets[@]}"; do
        cache="$cache_root/$model/$dataset/cache"
        target="$out/$model/$dataset"
        kind=other
        extra=()
        case "$dataset" in
            cp) kind=cp; extra+=(--cp-slices) ;;
            inj) kind=inj ;;
        esac
        if [[ -n "${SOURCE:-}" ]]; then
            extra+=(--source "$cache_root/$model/$SOURCE/cache")
            if [[ "${TARGET_CAL:-1}" == 1 ]]; then extra+=(--target-cal); fi
            target="$out/$model/${SOURCE}_to_$dataset"
        fi
        if [[ "${MODE:-controls}" == factors ]]; then target="${target}_factors"; fi
        "$py" -m experiments.histoflow_four.h1_eval --cache "$cache" --out "$target" "${opts[@]}" "${extra[@]}"
        "$py" -m experiments.histoflow_four.h1_audit --cache "$cache" --scores "$target" \
            --dataset "$kind" --out "$target/audit.json"
    done
done
