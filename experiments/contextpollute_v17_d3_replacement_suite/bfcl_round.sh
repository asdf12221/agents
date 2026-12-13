#!/usr/bin/env bash
# Multi-turn execution and grading happen only in the local, isolated BFCL environment.
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
py=${PYTHON:-/home/jingyue/icml2027/.envs/commcp/bin/python}
bfpy=${BFCL_PYTHON:-$HOME/icml2027/.envs/bfcl_v17/bin/python}
model=${QWEN8B_MODEL:-models/Qwen3-8B}
base=$(realpath "${OUT_BASE:-results/contextpollute_v17_d3_replace}")
ids=${GPU_IDS:-0,1,2,3}
read -ra gpu <<< "${ids//,/ }"
modes=(vanilla r1_flip_replay r2_attn_minus_entity r3_voi_gate_replay)
checkpoint="$base/r3_voi_qwen8b/voi_gate.pt"
if [[ "${BFCL_PILOT:-0}" == 1 ]]; then
    modes=(vanilla)
else
    test -s "$checkpoint"
fi
cats=multi_turn_base,multi_turn_long_context
[[ ${#gpu[@]} -ge ${#modes[@]} ]] || exit 2
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
serve() (
    set -eu
    local mode=$1 g=$2 port=$3
    export BFCL_PROJECT_ROOT="$base/bfcl_multiturn_qwen8b/$mode"
    local arm="$BFCL_PROJECT_ROOT"
    mkdir -p "$arm"/{logs,result,score}
    export OPENAI_BASE_URL="http://127.0.0.1:$port/v1"
    local check=() gen=(--test-category "$cats") core=(--model Qwen/Qwen3-8B-FC)
    if [[ "${BFCL_PILOT:-0}" == 1 ]]; then
        echo '{"multi_turn_base":["multi_turn_base_0"]}' > "$arm/test_case_ids_to_generate.json"
        gen=(--run-ids)
        cats=multi_turn_base
        check=(--partial-eval)
    fi
    while [ "$(nvidia-smi -i "$g" --query-gpu=memory.free --format=csv,noheader,nounits)" -lt 19500 ]; do sleep 45; done
    local cap='import sys,torch,runpy;torch.cuda.set_per_process_memory_fraction(0.755,0);sys.argv.pop(0);runpy.run_path(sys.argv[0],run_name="__main__")'
    CUDA_VISIBLE_DEVICES="$g" "$py" -c "$cap" "$d/serve_v17_bfcl_multiturn.py" --mode "$mode" --model "$model" --voi-ckpt "$checkpoint" --port "$port" --host 127.0.0.1 --offload-base-kv --trace-log "$arm/trace.jsonl" >"$arm/logs/server.log" 2>&1 &
    pid=$!
    trap 'kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true' EXIT
    local ready=0
    for i in {1..120}; do
        kill -0 "$pid" || exit 1
        if grep -q 'Serving ' "$arm/logs/server.log" && curl -fsS --noproxy '*' "http://127.0.0.1:$port/health" >/dev/null; then ready=1; break; fi
        sleep 2
    done
    [[ $ready == 1 ]] || exit 1
    "$bfpy" "$d/bfcl_local.py" generate "${core[@]}" "${gen[@]}" --num-threads 1 >"$arm/logs/generate.log" 2>&1
    test -s "$arm/trace.jsonl"
    if grep -q 'Traceback' "$arm/logs/server.log"; then exit 1; fi
    "$bfpy" "$d/bfcl_local.py" evaluate "${core[@]}" --test-category "$cats" "${check[@]}" >"$arm/logs/eval.log" 2>&1
    "$py" "$d/serve_v17_bfcl_multiturn.py" --summarize-trace "$arm/trace.jsonl" > "$arm/trace_summary.txt"
    "$py" "$d/validate_bfcl.py" "$arm" "${BFCL_PILOT:-0}"
    echo "$(date -Is) evaluated $mode"
)
pids=()
for i in "${!modes[@]}"; do
    serve "${modes[i]}" "${gpu[i]}" "$((${BFCL_BASE_PORT:-18080}+i))" &
    pids+=($!)
done
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
exit "$fail"
