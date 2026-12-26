#!/usr/bin/env bash
# Run from the repository root. One foreground process per accelerator.
set -euo pipefail
task="${1:-controlled}"
py="${PY:-python3}"
model="${MODEL:-models/Qwen3-4B}"
device="${DEVICE:-cuda}"
out="${OUT:-outputs/histoflow_four/$(basename "$model")/$task}"
cp_dir="${CP_DIR:-third_party/Contextpollute/data}"
security="${SECURITY_DIR:-results/histoflow_security_ipi/data}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export PYTHONUNBUFFERED=1
args=()
case "$task" in
    controlled) args+=(--controlled) ;;
    cp) args+=(--train "$cp_dir/val.jsonl" --test "$cp_dir/test_ood_600.jsonl") ;;
    bfcl|bfcl_clean_template)
        dir="${BFCL_DIR:-results/histoflow_v4_slim/data/bfcl_mt}"
        args+=(--train "$dir/bfcl_mt_train.jsonl" --test "$dir/bfcl_mt_test.jsonl")
        if [[ "$task" == bfcl_clean_template ]]; then args+=(--strip-templates); fi ;;
    ipi)
        prefix="${IPI_PREFIX:-$security/bfcl_ipi/bfcl_ipi_distractor}"
        args+=(--train "${prefix}_train.jsonl" --test "${prefix}_test.jsonl") ;;
    inj)
        prefix="${INJ_PREFIX:-$security/injecagent/injecagent}"
        args+=(--train "${prefix}_train.jsonl" --test "${prefix}_test.jsonl") ;;
    jsonl) args+=(--train "${TRAIN:?set TRAIN}" --test "${TEST:?set TEST}") ;;
    legacy)
        mkdir -p "$out"
        if [[ -e "$out/legacy.json" ]]; then echo "Use fresh OUT" >&2; exit 1; fi
        exec "$py" experiments/histoflow_v4_slim_v4/run_v4_slim.py --cache "${NPZ:?set NPZ}" \
            --out "$out/legacy.json" --device "$device" --epochs "${EPOCHS:-140}" ;;
    *) echo "Choose controlled, cp, bfcl, bfcl_clean_template, ipi, inj, jsonl, legacy" >&2; exit 2 ;;
esac
args+=(--train-groups "${TRAIN_GROUPS:-0}" --test-groups "${TEST_GROUPS:-0}")
run=("$py" -m experiments.histoflow_four)
"${run[@]}" plan "${args[@]}"
"${run[@]}" extract "${args[@]}" --out "$out/cache" --model "$model" --device "$device" \
    --revision "${REVISION:-local}" --max-length "${MAX_LENGTH:-16384}" --chunk "${CHUNK:-2}" \
    --prefill "${PREFILL:-512}" --arms "${ARMS:-all}" --delta "${DELTA:-0.25}" --dtype "${DTYPE:-auto}"
read -r -a seeds <<< "${SEEDS:-42 43 44}"
score=("${run[@]}" score --cache "$out/cache" --seeds "${seeds[@]}" --epochs "${EPOCHS:-140}"
       --alpha "${ALPHA:-0.1}" --device "${FLOW_DEVICE:-$device}" --aggregation "${AGG:-soft_margin}")
"${score[@]}" --out "$out/scores"
if [[ -n "${SOURCE_CACHE:-}" ]]; then
    "${score[@]}" --source "$SOURCE_CACHE" --out "$out/transfer"
    "${score[@]}" --source "$SOURCE_CACHE" --target-cal --out "$out/transfer_recal"
fi
