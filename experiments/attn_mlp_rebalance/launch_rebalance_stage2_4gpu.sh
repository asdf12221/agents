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
CP_DATA="$PROJ/third_party/Contextpollute/data/test_ood_600.jsonl"
IPI_DATA="$PROJ/results/histoflow_security_ipi/data/bfcl_ipi/bfcl_ipi_test.jsonl"
CP_REPO="$PROJ/third_party/Contextpollute"

ARMS="vanilla,opp_damping,uniform_mlp_damping,random_dir_control,reverse_sign_control,attn_boost,hard_kv_mask"

launch_one() {
    local gpu="$1"
    local name="$2"
    local model="$3"
    local data="$4"
    local repo_flag="$5"
    local out_json="$OUT_ROOT/$name/stage2_frac050_g100.json"
    local log_file="$LOG_DIR/s2_${name}.log"
    mkdir -p "$OUT_ROOT/$name"

    nohup bash -c "
        export CUDA_VISIBLE_DEVICES=$gpu
        export TOKENIZERS_PARALLELISM=false
        export PYTHONUNBUFFERED=1
        cd $PROJ
        /usr/local/bin/train-run $PY -u $SCRIPT \
            --model $model \
            --data $data \
            --out $out_json \
            $repo_flag \
            --arms $ARMS \
            --start-layer-frac 0.50 \
            --end-layer-frac 1.00 \
            --gamma 1.0 \
            --alpha 0.30 \
            --beta 0.30 \
            --max-samples 200 \
            --max-new-tokens 192 \
            --dtype bfloat16 \
            --seed 42
        echo DONE_S2_${name}
    " > "$log_file" 2>&1 < /dev/null &
    echo "Launched $name on GPU $gpu (PID=$!) -> $log_file"
}

launch_one 2 "cp_qwen3_4b"    "$QWEN"  "$CP_DATA"  "--repo-root $CP_REPO"
launch_one 3 "cp_llama32_3b"  "$LLAMA" "$CP_DATA"  "--repo-root $CP_REPO"
launch_one 4 "ipi_qwen3_4b"   "$QWEN"  "$IPI_DATA" ""
launch_one 7 "ipi_llama32_3b" "$LLAMA" "$IPI_DATA" ""
