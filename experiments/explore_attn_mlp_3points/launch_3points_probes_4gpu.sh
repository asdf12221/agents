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
INJ_DATA="$PROJ/results/histoflow_security_ipi/data/injecagent/injecagent_test.jsonl"

launch_suite() {
    local gpu="$1"
    local name="$2"
    local model="$3"
    local data="$4"
    local extra_inj="$5"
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
            --model $model --data $data --out $out_dir/probe3b_late_jump.json \
            --late-frac 0.75 --max-samples 200 --dtype bfloat16

        if [ -n '$extra_inj' ] && [ -f '$INJ_DATA' ]; then
            echo '=== [Probe 3B - InjecAgent] Late-vs-Early Jump Detector ==='
            /usr/local/bin/train-run $PY -u $EXP/probe_3b_late_jump_detector.py \
                --model $model --data $INJ_DATA --out $OUT_ROOT/inj_${extra_inj}/probe3b_late_jump.json \
                --late-frac 0.75 --max-samples 200 --dtype bfloat16
        fi

        echo '=== [Probe 3A] MLP Cascade Extinguish Check ==='
        /usr/local/bin/train-run $PY -u $EXP/probe_3a_mlp_cascade_check.py \
            --model $model --data $data --out $out_dir/probe3a_mlp_cascade.json \
            --start-layer-frac 0.70 --max-samples 150 --dtype bfloat16

        echo '=== [Probe 1] Layer-Boundary Sweep ==='
        /usr/local/bin/train-run $PY -u $EXP/probe_1_layer_boundary.py \
            --model $model --data $data --out $out_dir/probe1_layer_boundary.json \
            --max-samples 150 --max-new-tokens 192 --dtype bfloat16

        echo '=== [Probe 2] Poison-Reading Head Anatomy & Random-Head Control ==='
        /usr/local/bin/train-run $PY -u $EXP/probe_2_poison_heads.py \
            --model $model --data $data --out $out_dir/probe2_poison_heads.json \
            --start-layer-frac 0.70 --max-samples 150 --max-new-tokens 192 --dtype bfloat16

        echo DONE_PROBES_${name}
    " > "$log_file" 2>&1 < /dev/null &
    echo "Launched probes $name on GPU $gpu (PID=$!) -> $log_file"
}

# GPUs passed as arguments: GPU_IPI_QWEN GPU_CP_QWEN GPU_IPI_LLAMA GPU_CP_LLAMA
launch_suite "$1" "ipi_qwen3_4b"   "$QWEN"  "$IPI_DATA" "qwen3_4b"
launch_suite "$2" "cp_qwen3_4b"    "$QWEN"  "$CP_DATA"  ""
launch_suite "$3" "ipi_llama32_3b" "$LLAMA" "$IPI_DATA" "llama32_3b"
launch_suite "$4" "cp_llama32_3b"  "$LLAMA" "$CP_DATA"  ""
