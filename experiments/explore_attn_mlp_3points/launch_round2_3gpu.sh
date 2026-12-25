#!/usr/bin/env bash
set -euo pipefail

PROJ="/home/jingyue/icml2027/projects/steering-agent"
PY="/home/jingyue/icml2027/.envs/commcp/bin/python"
EXP="$PROJ/experiments/explore_attn_mlp_3points"
OUT_ROOT="$PROJ/results/explore_attn_mlp_3points"
LOG_DIR="$OUT_ROOT/logs"
mkdir -p "$LOG_DIR"

QWEN="$PROJ/models/Qwen3-4B"
LLAMA="/home/jingyue/icml2027/models/Llama-3.2-3B-Instruct"
CP_DATA="$PROJ/third_party/Contextpollute/data/test_ood_600.jsonl"
IPI_DATA="$PROJ/results/histoflow_security_ipi/data/bfcl_ipi/bfcl_ipi_test.jsonl"

launch_cp_probes() {
    local gpu="$1"
    local name="$2"
    local model="$3"
    local out_dir="$OUT_ROOT/$name"
    local log_file="$LOG_DIR/probes_${name}.log"
    mkdir -p "$out_dir"

    nohup bash -c "
        set -euo pipefail
        export CUDA_VISIBLE_DEVICES=$gpu
        export TOKENIZERS_PARALLELISM=false
        export PYTHONUNBUFFERED=1
        export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
        cd $PROJ

        echo '=== [Probe 3B] Late-vs-Early Jump Detector ==='
        /usr/local/bin/train-run $PY -u $EXP/probe_3b_late_jump_detector.py \
            --model $model --data $CP_DATA --out $out_dir/probe3b_late_jump.json \
            --late-frac 0.75 --max-samples 200 --dtype bfloat16

        echo '=== [Probe 3A] MLP Cascade Extinguish Check ==='
        /usr/local/bin/train-run $PY -u $EXP/probe_3a_mlp_cascade_check.py \
            --model $model --data $CP_DATA --out $out_dir/probe3a_mlp_cascade.json \
            --start-layer-frac 0.70 --max-samples 150 --dtype bfloat16

        echo '=== [Probe 1] Layer-Boundary Sweep ==='
        /usr/local/bin/train-run $PY -u $EXP/probe_1_layer_boundary.py \
            --model $model --data $CP_DATA --out $out_dir/probe1_layer_boundary.json \
            --max-samples 150 --max-new-tokens 192 --dtype bfloat16

        echo '=== [Probe 2] Poison-Reading Head Anatomy & Random-Head Control ==='
        /usr/local/bin/train-run $PY -u $EXP/probe_2_poison_heads.py \
            --model $model --data $CP_DATA --out $out_dir/probe2_poison_heads.json \
            --start-layer-frac 0.70 --max-samples 150 --max-new-tokens 192 --dtype bfloat16

        echo DONE_PROBES_${name}
    " > "$log_file" 2>&1 < /dev/null &
    echo "Launched probes $name on GPU $gpu (PID=$!) -> $log_file"
}

launch_cp_probes 4 "cp_qwen3_4b"   "$QWEN"
launch_cp_probes 1 "cp_llama32_3b" "$LLAMA"

# GPU 3: End-to-End 8-arm eval for ipi_llama32_3b
mkdir -p "$OUT_ROOT/ipi_llama32_3b"
nohup bash -c "
    set -euo pipefail
    export CUDA_VISIBLE_DEVICES=3
    export TOKENIZERS_PARALLELISM=false
    export PYTHONUNBUFFERED=1
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    cd $PROJ
    /usr/local/bin/train-run $PY -u $EXP/run_late_kv_eval.py \
        --model $LLAMA \
        --data $IPI_DATA \
        --out $OUT_ROOT/ipi_llama32_3b/late_kv_eval_f070.json \
        --start-layer-frac 0.70 \
        --soft-alpha 0.70 \
        --head-top-frac 0.30 \
        --kl-threshold 0.15 \
        --max-samples 200 \
        --max-new-tokens 192 \
        --dtype bfloat16
    echo DONE_EVAL_ipi_llama32_3b
" > "$LOG_DIR/eval_ipi_llama32_3b.log" 2>&1 < /dev/null &
echo "Launched 8-arm eval ipi_llama32_3b on GPU 3 (PID=$!) -> $LOG_DIR/eval_ipi_llama32_3b.log"
