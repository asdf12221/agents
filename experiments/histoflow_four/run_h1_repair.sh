#!/usr/bin/env bash
# Run at the repository root. Pick one stage per invocation.
set -euo pipefail
stage="${1:-equal}"
py="${PY:-python3}"
root="${OUT:-outputs/h1_repair}"
model="${MODEL:-models/Qwen3-1.7B}"
cache="${CACHE_ROOT:-outputs/histoflow_four/Qwen3-1.7B}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}" TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
mod=experiments.histoflow_four
model_flags=(--model "$model" --device "${DEVICE:-cuda}" --dtype "${DTYPE:-bfloat16}" --retention "${RETENTION:-0.25}")
fit_flags=(--epochs "${EPOCHS:-140}" --device "${FLOW_DEVICE:-cpu}")
case "$stage" in
    equal|measure|rank)
        if [[ "$stage" != rank ]]; then
            "$py" -m "$mod.h1_trials" "${model_flags[@]}" --out "$root/equal" \
                --fit "${FIT:-120}" --cal "${CAL:-60}" --test "${TEST:-24}" --seed "${SEED:-17041}" \
                --verify "${VERIFY:-3}"
        fi
        if [[ "$stage" != measure ]]; then
            opt=()
            if [[ "${SLOT_GAP:-0}" = 1 ]]; then opt+=(--slot-gap); fi
            "$py" -m "$mod.h1_rank" --cache "$root/equal" --dataset equal --out "$root/equal_pred" \
                "${fit_flags[@]}" "${opt[@]}"
            "$py" -m "$mod.h1_impact" --measure "$root/equal" --scores "$root/equal_pred" \
                --out "$root/equal_pred/summary.json"
        fi
        ;;
    cp|inj)
        "$py" -m "$mod.h1_rank" --cache "$cache/$stage/cache" --dataset "$stage" \
            --out "$root/$stage" "${fit_flags[@]}"
        ;;
    actions)
        actions="${ACTIONS_OUT:-$root/cp_actions}"
        "$py" -m "$mod.h1_cp_actions" "${model_flags[@]}" --cache "$cache/cp/cache" \
            --scores "$root/cp" --test "${CP_TEST:-third_party/Contextpollute/data/test_ood_600.jsonl}" \
            --out "$actions" --groups "${N_GROUPS:-24}" --skip-groups "${SKIP_GROUPS:-0}" \
            --verify "${VERIFY:-2}" --max-new "${MAX_NEW:-96}"
        "$py" -m "$mod.h1_impact" --measure "$actions" --cp-cache "$cache/cp/cache" --out "$actions/summary.json"
        ;;
    *) echo 'Use equal, measure, rank, cp, inj or actions' >&2; exit 2 ;;
esac
