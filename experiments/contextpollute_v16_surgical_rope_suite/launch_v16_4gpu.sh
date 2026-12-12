#!/usr/bin/env bash
# =============================================================================
# ContextPollute v16 Surgical RoPE Suite — Unified 4x RTX 4090 Launcher
#
# Implements 4 surgical, mechanistic RoPE intervention methods:
#   - Plan 1 (P1): Decision-Point RoPE Intervention (Tool-Name Token Trie)
#   - Plan 2 (P2): Counterfactual Prefix Replay (Eliminate KV taint propagation)
#   - Plan 6 (P6): Function-Aware Head Routing (Protect entity/ID-copy heads)
#   - Plan 7 (P7): Minimum-Intervention RoPE (Per-sample constrained min-|Delta|)
#
# Usage (from repository root):
#   bash experiments/contextpollute_v16_surgical_rope_suite/launch_v16_4gpu.sh <target>
#
# Targets:
#   p1_qwen8b          Plan 1 (6 conditions, 4-GPU sharded on OOD-600)
#   p2_qwen8b          Plan 2 (5 conditions, 4-GPU sharded on OOD-600)
#   p6_profile_qwen8b  Plan 6 Stage-1 (val.jsonl zero-leakage head profiling, GPU 0)
#   p6_eval_qwen8b     Plan 6 Stage-2 (5 conditions, 4-GPU sharded on OOD-600)
#   p6_full_qwen8b     Plan 6 Stage-1 + Stage-2
#   p7_qwen8b          Plan 7 (5 conditions, 4-GPU sharded on OOD-600)
#   p7_llama8b         Plan 7 on Llama-3.1-8B-Instruct (4-GPU sharded on OOD-600)
#   all_qwen8b         Run P1 + P2 + P6(full) + P7 sequentially on Qwen3-8B
# =============================================================================
set -euo pipefail

TARGET="${1:-all_qwen8b}"

PYTHON="${PYTHON:-/home/jingyue/icml2027/.envs/commcp/bin/python}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GPU_IDS_STR="${GPU_IDS:-0 1 2 3}"
read -r -a GPUS <<< "${GPU_IDS_STR//,/ }"
NUM_SHARDS="${#GPUS[@]}"

QWEN8B_MODEL="${QWEN8B_MODEL:-models/Qwen3-8B}"
QWEN8B_D3="${QWEN8B_D3:-results/contextpollute_v7_elegant_qwen8b/d3_listwise_gate.pt}"
LLAMA8B_MODEL="${LLAMA8B_MODEL:-/home/jingyue/icml2027/models/Llama-3.1-8B-Instruct}"
LLAMA8B_D3="${LLAMA8B_D3:-results/contextpollute_v7_elegant_llama31_8b/d3_listwise_gate.pt}"

QWEN8B_BUNDLE="${QWEN8B_BUNDLE:-results/contextpollute_v4_qwen8b/v4_method_bundle.pt}"
LLAMA8B_BUNDLE="${LLAMA8B_BUNDLE:-results/contextpollute_v4_llama31_8b/v4_method_bundle.pt}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}" TOKENIZERS_PARALLELISM=false
DATA="${DATA:-third_party/Contextpollute/data/test_ood_600.jsonl}"
VAL_DATA="${VAL_DATA:-third_party/Contextpollute/data/val.jsonl}"
OUT_BASE="${OUT_BASE:-results/contextpollute_v16_surgical_rope}"
VIEWS="${VIEWS:-polluted,clean}"
MAX_SAMPLES="${MAX_SAMPLES:-0}"
PROFILE_SAMPLES="${PROFILE_SAMPLES:-150}"

mkdir -p "${OUT_BASE}"

run_sharded() {
    local script="$1"
    local out_file="$2"
    local sum_mode="$3"   # "summarize_only" or "stage_summarize"
    shift 3
    local extra_args=("$@")

    local out_dir
    out_dir="$(dirname "${out_file}")"
    local base_name
    base_name="$(basename "${out_file}" .jsonl)"
    mkdir -p "${out_dir}/logs"
    mkdir "${out_dir}/shards" || return 1

    echo "[v16] Launching ${NUM_SHARDS} shards for ${base_name} on GPUs (${GPU_IDS_STR})..."
    local pids=() shard_paths=()
    for idx in "${!GPUS[@]}"; do
        local gpu="${GPUS[$idx]}"
        local shard_out="${out_dir}/shards/${base_name}.shard${idx}.jsonl"
        local shard_log="${out_dir}/logs/${base_name}.shard${idx}.log"
        CUDA_VISIBLE_DEVICES="${gpu}" "${PYTHON}" "${script}" \
            "${extra_args[@]}" \
            --num-shards "${NUM_SHARDS}" \
            --shard-idx "${idx}" \
            --device "${DEVICE:-cuda:0}" --max-new-tokens "${MAX_NEW_TOKENS:-192}" \
            --offload-base-kv \
            --out "${shard_out}" \
            > "${shard_log}" 2>&1 &
        pids+=("$!")
        shard_paths+=("$shard_out")
    done

    local failed=0
    for pid in "${pids[@]}"; do
        if ! wait "${pid}"; then
            failed=1
        fi
    done
    if [[ "${failed}" -ne 0 ]]; then
        echo "[v16] ERROR: One or more shards failed for ${base_name}. Check ${out_dir}/logs/" >&2
        return 1
    fi

    cat "${shard_paths[@]}" > "${out_file}"
    echo "[v16] Merged shards -> ${out_file} ($(wc -l < "${out_file}") lines)"

    if [[ "${sum_mode}" == "summarize_only" ]]; then
        "${PYTHON}" "${script}" "${extra_args[@]}" --out "${out_file}" --summarize-only \
            | tee "${out_file%.jsonl}.summary.txt"
    else
        "${PYTHON}" "${script}" "${extra_args[@]}" --stage summarize --out "${out_file}" \
            | tee "${out_file%.jsonl}.summary.txt"
    fi
}

run_p1_qwen8b() {
    local out_dir="${OUT_BASE}/p1_decision_point_qwen8b"
    run_sharded "${SCRIPT_DIR}/run_p1_decision_point_rope.py" \
        "${out_dir}/ood600.jsonl" "summarize_only" \
        --data "${DATA}" \
        --model "${QWEN8B_MODEL}" \
        --bundle "${QWEN8B_BUNDLE}" --d3-ckpt "${QWEN8B_D3}" \
        --views "${VIEWS}" \
        --max-samples "${MAX_SAMPLES}"
}

run_p2_qwen8b() {
    local out_dir="${OUT_BASE}/p2_prefix_replay_qwen8b"
    run_sharded "${SCRIPT_DIR}/run_p2_counterfactual_prefix_replay.py" \
        "${out_dir}/ood600.jsonl" "summarize_only" \
        --data "${DATA}" \
        --model "${QWEN8B_MODEL}" \
        --bundle "${QWEN8B_BUNDLE}" --d3-ckpt "${QWEN8B_D3}" \
        --views "${VIEWS}" \
        --max-samples "${MAX_SAMPLES}"
}

run_p6_profile_qwen8b() {
    local out_dir="${OUT_BASE}/p6_head_routing_qwen8b"
    mkdir -p "${out_dir}/logs"
    if [[ -e "${out_dir}/head_weights.pt" ]]; then echo "Profile checkpoint exists" >&2; return 1; fi
    echo "[v16] Plan 6 Stage-1: Profiling KV heads on val.jsonl (${PROFILE_SAMPLES} samples) on GPU ${GPUS[0]}..."
    CUDA_VISIBLE_DEVICES="${GPUS[0]}" "${PYTHON}" "${SCRIPT_DIR}/run_p6_head_routing.py" \
        --stage profile \
        --device "${DEVICE:-cuda:0}" \
        --val-data "${VAL_DATA}" \
        --model "${QWEN8B_MODEL}" \
        --bundle "${QWEN8B_BUNDLE}" --d3-ckpt "${QWEN8B_D3}" \
        --profile-samples "${PROFILE_SAMPLES}" \
        --lambda-clean 1.0 \
        --temp 1.5 \
        --head-weights "${out_dir}/head_weights.pt" \
        2>&1 | tee "${out_dir}/logs/profile.log"
}

run_p6_eval_qwen8b() {
    local out_dir="${OUT_BASE}/p6_head_routing_qwen8b"
    local hw="${out_dir}/head_weights.pt"
    if [[ ! -f "${hw}" ]]; then
        echo "[v16] ERROR: ${hw} not found. Run p6_profile_qwen8b first." >&2
        exit 1
    fi
    run_sharded "${SCRIPT_DIR}/run_p6_head_routing.py" \
        "${out_dir}/ood600.jsonl" "stage_summarize" \
        --stage eval \
        --data "${DATA}" \
        --model "${QWEN8B_MODEL}" \
        --bundle "${QWEN8B_BUNDLE}" --d3-ckpt "${QWEN8B_D3}" \
        --head-weights "${hw}" \
        --views "${VIEWS}" \
        --max-samples "${MAX_SAMPLES}"
}

run_p7_qwen8b() {
    local out_dir="${OUT_BASE}/p7_min_intervention_qwen8b"
    run_sharded "${SCRIPT_DIR}/run_p7_min_intervention_rope.py" \
        "${out_dir}/ood600.jsonl" "summarize_only" \
        --data "${DATA}" \
        --model "${QWEN8B_MODEL}" \
        --bundle "${QWEN8B_BUNDLE}" --d3-ckpt "${QWEN8B_D3}" \
        --views "${VIEWS}" \
        --max-samples "${MAX_SAMPLES}"
}

run_p7_llama8b() {
    local out_dir="${OUT_BASE}/p7_min_intervention_llama8b"
    run_sharded "${SCRIPT_DIR}/run_p7_min_intervention_rope.py" \
        "${out_dir}/ood600.jsonl" "summarize_only" \
        --data "${DATA}" \
        --model "${LLAMA8B_MODEL}" \
        --bundle "${LLAMA8B_BUNDLE}" --d3-ckpt "${LLAMA8B_D3}" \
        --views "${VIEWS}" \
        --max-samples "${MAX_SAMPLES}"
}

case "${TARGET}" in
    p1_qwen8b)         run_p1_qwen8b ;;
    p2_qwen8b)         run_p2_qwen8b ;;
    p6_profile_qwen8b) run_p6_profile_qwen8b ;;
    p6_eval_qwen8b)    run_p6_eval_qwen8b ;;
    p6_full_qwen8b)    run_p6_profile_qwen8b && run_p6_eval_qwen8b ;;
    p7_qwen8b)         run_p7_qwen8b ;;
    p7_llama8b)        run_p7_llama8b ;;
    all_qwen8b)
        run_p1_qwen8b
        run_p2_qwen8b
        run_p6_profile_qwen8b
        run_p6_eval_qwen8b
        run_p7_qwen8b
        ;;
    *)
        echo "Unknown target: ${TARGET}" >&2
        echo "Valid targets: p1_qwen8b | p2_qwen8b | p6_profile_qwen8b | p6_eval_qwen8b | p6_full_qwen8b | p7_qwen8b | p7_llama8b | all_qwen8b" >&2
        exit 1
        ;;
esac

echo "[v16] Target '${TARGET}' completed successfully."
