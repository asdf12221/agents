#!/usr/bin/env bash
set -euo pipefail

PROJ="/home/jingyue/icml2027/projects/steering-agent"
PY="/home/jingyue/icml2027/.envs/commcp/bin/python"
SCRIPT="$PROJ/experiments/attn_mlp_rebalance/stage2_eval_rebalance.py"
OUT_ROOT="$PROJ/results/attn_mlp_rebalance"
LOG_DIR="$OUT_ROOT/logs"
mkdir -p "$LOG_DIR"

QWEN="$PROJ/models/Qwen3-4B"
LLAMA="/home/jingyue/icml2027/models/Llama-3.2-3B-Instruct"
IPI_DATA="$PROJ/results/histoflow_security_ipi/data/bfcl_ipi/bfcl_ipi_test.jsonl"
ARMS="vanilla,opp_damping,random_dir_control,reverse_sign_control,hard_kv_mask"

launch_gentle() {
    local gpu="$1"
    local name="$2"
    local model="$3"
    local out_json="$OUT_ROOT/$name/stage2_frac065_g035_c010.json"
    local log_file="$LOG_DIR/s2_gentle_${name}.log"
    mkdir -p "$OUT_ROOT/$name"

    nohup bash -c "
        export CUDA_VISIBLE_DEVICES=$gpu
        export TOKENIZERS_PARALLELISM=false
        export PYTHONUNBUFFERED=1
        cd $PROJ
        /usr/local/bin/train-run $PY -u $SCRIPT \
            --model $model \
            --data $IPI_DATA \
            --out $out_json \
            --arms $ARMS \
            --start-layer-frac 0.65 \
            --end-layer-frac 1.00 \
            --gamma 0.35 \
            --min-opp-cos 0.10 \
            --max-samples 200 \
            --max-new-tokens 192 \
            --dtype bfloat16 \
            --seed 42
        echo DONE_S2_GENTLE_${name}
    " > "$log_file" 2>&1 < /dev/null &
    echo "Launched gentle $name on GPU $gpu (PID=$!) -> $log_file"
}

launch_gentle 4 "ipi_qwen3_4b"   "$QWEN"
launch_gentle 7 "ipi_llama32_3b" "$LLAMA"
