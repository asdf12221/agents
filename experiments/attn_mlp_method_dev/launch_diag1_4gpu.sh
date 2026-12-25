#!/usr/bin/env bash
set -euo pipefail

PROJ="/home/jingyue/icml2027/projects/steering-agent"
PY="/home/jingyue/icml2027/.envs/commcp/bin/python"
SCRIPT="$PROJ/experiments/attn_mlp_method_dev/diag_1_true_mech_and_subspan.py"
OUT_ROOT="$PROJ/results/attn_mlp_method_dev"
LOG_DIR="$OUT_ROOT/logs"
mkdir -p "$LOG_DIR"

QWEN="$PROJ/models/Qwen3-4B"
LLAMA="/home/jingyue/icml2027/models/Llama-3.2-3B-Instruct"
CP_DATA="$PROJ/third_party/Contextpollute/data/test_ood_600.jsonl"
IPI_DATA="$PROJ/results/histoflow_security_ipi/data/bfcl_ipi/bfcl_ipi_test.jsonl"
INJ_DATA="$PROJ/results/histoflow_security_ipi/data/injecagent/injecagent_test.jsonl"

launch_one() {
    local gpu="$1"
    local name="$2"
    local model="$3"
    local data="$4"
    local extra_inj="$5"
    local log_file="$LOG_DIR/diag1_${name}.log"
    mkdir -p "$OUT_ROOT/$name"

    nohup bash -c "
        set -euo pipefail
        export CUDA_VISIBLE_DEVICES=$gpu
        export TOKENIZERS_PARALLELISM=false
        export PYTHONUNBUFFERED=1
        export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
        cd $PROJ
        /usr/local/bin/train-run $PY -u $SCRIPT \
            --model $model --data $data --out $OUT_ROOT/$name/diag1_summary.json \
            --max-samples 150 --dtype bfloat16
        if [ -n '$extra_inj' ] && [ -f '$INJ_DATA' ]; then
            /usr/local/bin/train-run $PY -u $SCRIPT \
                --model $model --data $INJ_DATA --out $OUT_ROOT/inj_${extra_inj}/diag1_summary.json \
                --max-samples 150 --dtype bfloat16
        fi
        echo DONE_DIAG1_${name}
    " > "$log_file" 2>&1 < /dev/null &
    echo "Launched diag1 $name on GPU $gpu (PID=$!) -> $log_file"
}

launch_one 7 "ipi_qwen3_4b"   "$QWEN"  "$IPI_DATA" "qwen3_4b"
launch_one 4 "cp_qwen3_4b"    "$QWEN"  "$CP_DATA"  ""
launch_one 1 "ipi_llama32_3b" "$LLAMA" "$IPI_DATA" "llama32_3b"
launch_one 0 "cp_llama32_3b"  "$LLAMA" "$CP_DATA"  ""
