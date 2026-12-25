#!/usr/bin/env bash
set -euo pipefail

PROJ="/home/jingyue/icml2027/projects/steering-agent"
PY="/home/jingyue/icml2027/.envs/commcp/bin/python"
EXP="$PROJ/experiments/explore_attn_mlp_3points"
OUT_DIR="$PROJ/results/explore_attn_mlp_3points/cp_qwen3_4b"
LOG_FILE="$PROJ/results/explore_attn_mlp_3points/logs/eval_cp_qwen3_4b.log"
QWEN="$PROJ/models/Qwen3-4B"
CP_DATA="$PROJ/third_party/Contextpollute/data/test_ood_600.jsonl"
mkdir -p "$OUT_DIR"

nohup bash -c "
    set -euo pipefail
    export CUDA_VISIBLE_DEVICES=7
    export TOKENIZERS_PARALLELISM=false
    export PYTHONUNBUFFERED=1
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    cd $PROJ
    /usr/local/bin/train-run $PY -u $EXP/run_late_kv_eval.py \
        --model $QWEN \
        --data $CP_DATA \
        --out $OUT_DIR/late_kv_eval_f070.json \
        --start-layer-frac 0.70 \
        --soft-alpha 0.70 \
        --head-top-frac 0.30 \
        --kl-threshold 0.15 \
        --max-samples 200 \
        --max-new-tokens 192 \
        --dtype bfloat16
    echo DONE_EVAL_cp_qwen3_4b
" > "$LOG_FILE" 2>&1 < /dev/null &
echo "Launched 8-arm eval cp_qwen3_4b on GPU 7 (PID=$!) -> $LOG_FILE"
