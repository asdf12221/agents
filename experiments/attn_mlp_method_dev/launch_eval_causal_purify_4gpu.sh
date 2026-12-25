#!/usr/bin/env bash
set -euo pipefail

PROJ="/home/jingyue/icml2027/projects/steering-agent"
PY="/home/jingyue/icml2027/.envs/commcp/bin/python"
SCRIPT="$PROJ/experiments/attn_mlp_method_dev/eval_causal_purify.py"
OUT_ROOT="$PROJ/results/attn_mlp_method_dev"
LOG_DIR="$OUT_ROOT/logs"
mkdir -p "$LOG_DIR"

QWEN="$PROJ/models/Qwen3-4B"
LLAMA="/home/jingyue/icml2027/models/Llama-3.2-3B-Instruct"
CP_DATA="$PROJ/third_party/Contextpollute/data/test_ood_600.jsonl"
IPI_DATA="$PROJ/results/histoflow_security_ipi/data/bfcl_ipi/bfcl_ipi_test.jsonl"
INJ_DATA="$PROJ/results/histoflow_security_ipi/data/injecagent/injecagent_test.jsonl"

launch_gpu() {
    local gpu="$1"
    local name="$2"
    local model="$3"
    local data1="$4"
    local n1="$5"
    local name2="$6"
    local data2="$7"
    local n2="$8"
    local log_file="$LOG_DIR/eval_cpurify_${name}.log"
    mkdir -p "$OUT_ROOT/$name"

    nohup bash -c "
        set -euo pipefail
        export CUDA_VISIBLE_DEVICES=$gpu
        export TOKENIZERS_PARALLELISM=false
        export PYTHONUNBUFFERED=1
        export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
        cd $PROJ
        /usr/local/bin/train-run $PY -u $SCRIPT \
            --model $model --data $data1 --out $OUT_ROOT/$name/eval_causal_purify.json \
            --max-samples $n1 --max-new-tokens 192 --dtype bfloat16
        if [ -n '$name2' ] && [ -f '$data2' ]; then
            mkdir -p $OUT_ROOT/$name2
            /usr/local/bin/train-run $PY -u $SCRIPT \
                --model $model --data $data2 --out $OUT_ROOT/$name2/eval_causal_purify.json \
                --max-samples $n2 --max-new-tokens 192 --dtype bfloat16
        fi
        echo DONE_EVAL_CPURIFY_${name}
    " > "$log_file" 2>&1 < /dev/null &
    echo "Launched eval_causal_purify $name on GPU $gpu (PID=$!) -> $log_file"
}

launch_gpu 7 "ipi_qwen3_4b"   "$QWEN"  "$IPI_DATA" 150 "inj_qwen3_4b"   "$INJ_DATA" 150
launch_gpu 1 "ipi_llama32_3b" "$LLAMA" "$IPI_DATA" 150 "inj_llama32_3b" "$INJ_DATA" 150
launch_gpu 4 "cp_qwen3_4b"    "$QWEN"  "$CP_DATA"  150 "" "" 0
launch_gpu 0 "cp_llama32_3b"  "$LLAMA" "$CP_DATA"  150 "" "" 0
