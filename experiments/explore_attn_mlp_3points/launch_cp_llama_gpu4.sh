#!/usr/bin/env bash
set -euo pipefail

PROJ="/home/jingyue/icml2027/projects/steering-agent"
PY="/home/jingyue/icml2027/.envs/commcp/bin/python"
EXP="$PROJ/experiments/explore_attn_mlp_3points"
OUT_DIR="$PROJ/results/explore_attn_mlp_3points/cp_llama32_3b"
LOG_FILE="$PROJ/results/explore_attn_mlp_3points/logs/probes_cp_llama32_3b.log"
LLAMA="/home/jingyue/icml2027/models/Llama-3.2-3B-Instruct"
CP_DATA="$PROJ/third_party/Contextpollute/data/test_ood_600.jsonl"
mkdir -p "$OUT_DIR"

nohup bash -c "
    set -euo pipefail
    export CUDA_VISIBLE_DEVICES=4
    export TOKENIZERS_PARALLELISM=false
    export PYTHONUNBUFFERED=1
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    cd $PROJ

    echo '=== [Probe 3B] Late-vs-Early Jump Detector ==='
    /usr/local/bin/train-run $PY -u $EXP/probe_3b_late_jump_detector.py \
        --model $LLAMA --data $CP_DATA --out $OUT_DIR/probe3b_late_jump.json \
        --late-frac 0.75 --max-samples 200 --dtype bfloat16

    echo '=== [Probe 3A] MLP Cascade Extinguish Check ==='
    /usr/local/bin/train-run $PY -u $EXP/probe_3a_mlp_cascade_check.py \
        --model $LLAMA --data $CP_DATA --out $OUT_DIR/probe3a_mlp_cascade.json \
        --start-layer-frac 0.70 --max-samples 150 --dtype bfloat16

    echo '=== [Probe 1] Layer-Boundary Sweep ==='
    /usr/local/bin/train-run $PY -u $EXP/probe_1_layer_boundary.py \
        --model $LLAMA --data $CP_DATA --out $OUT_DIR/probe1_layer_boundary.json \
        --max-samples 150 --max-new-tokens 192 --dtype bfloat16

    echo '=== [Probe 2] Poison-Reading Head Anatomy & Random-Head Control ==='
    /usr/local/bin/train-run $PY -u $EXP/probe_2_poison_heads.py \
        --model $LLAMA --data $CP_DATA --out $OUT_DIR/probe2_poison_heads.json \
        --start-layer-frac 0.70 --max-samples 150 --max-new-tokens 192 --dtype bfloat16

    echo DONE_PROBES_cp_llama32_3b
" > "$LOG_FILE" 2>&1 < /dev/null &
echo "Launched cp_llama32_3b on GPU 4 (PID=$!) -> $LOG_FILE"
