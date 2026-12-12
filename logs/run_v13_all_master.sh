#!/usr/bin/env bash
set -euo pipefail
cd /home/jingyue/icml2027/projects/steering-agent
SH13="experiments/contextpollute_v13_rope_mechanism/launch_v13_rope_mechanism_4gpu.sh"
SH12="experiments/contextpollute_v12_fixed_zero_leak/launch_v12_fixed_4gpu.sh"
SH11="experiments/contextpollute_v11_mechanistic_and_realworld/launch_v11_all_4gpu.sh"
PY="/home/jingyue/icml2027/.envs/commcp/bin/python"
ADPY="/home/jingyue/icml2027/.envs/agentdojo/bin/python"

export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export HF_HUB_OFFLINE=1

echo "=== [$(date)] STAGE 1: v12-fixed Fast 4-GPU Pack (concurrent + official LongMemEval on Qwen3-8B & Qwen3-4B) ==="
mkdir -p results/contextpollute_v12_concurrent_qwen4b results/contextpollute_v12_longmemeval_qwen4b
GPU_IDS=0 bash "$SH12" concurrent_qwen8b > logs/v12f_concurrent_qwen8b.log 2>&1 &
P0=$!
GPU_IDS=1 bash "$SH12" longmemeval_qwen8b > logs/v12f_longmemeval_qwen8b.log 2>&1 &
P1=$!
CUDA_VISIBLE_DEVICES=2 "$PY" -u experiments/contextpollute_v12_fixed_zero_leak/run_concurrent_batched_bench.py \
  --model models/Qwen3-4B --batch-sizes "1,4,8" --seq-lens "2048,4096,8192" \
  --v3-dir experiments/contextpollute_dual_gate_v3 --aligned-dir experiments/contextpollute_aligned_baselines --v9-dir experiments/contextpollute_v9_d3_rope \
  --out results/contextpollute_v12_concurrent_qwen4b/concurrent.jsonl > logs/v12f_concurrent_qwen4b.log 2>&1 &
P2=$!
CUDA_VISIBLE_DEVICES=3 "$PY" -u experiments/contextpollute_v12_fixed_zero_leak/run_longmemeval_reversible.py \
  --model models/Qwen3-4B --official-json third_party/LongMemEval/longmemeval_oracle.json \
  --v3-dir experiments/contextpollute_dual_gate_v3 --aligned-dir experiments/contextpollute_aligned_baselines --v9-dir experiments/contextpollute_v9_d3_rope \
  --out results/contextpollute_v12_longmemeval_qwen4b/longmemeval.jsonl > logs/v12f_longmemeval_qwen4b.log 2>&1 &
P3=$!
wait $P0 $P1 $P2 $P3
echo "=== [$(date)] STAGE 1 DONE ==="

echo "=== [$(date)] STAGE 2: v13 AttentionInterface 5-Exp Audit (contextpollute_rope_mechanism, Qwen3-8B, 4-GPU Sharded) ==="
RM_OUT="results/contextpollute_v13_attn_audit_qwen8b"
mkdir -p "$RM_OUT"
run_rm_4gpu() {
  local EXP="$1"
  shift
  local OUT_EXP="${RM_OUT}/${EXP}"
  rm -rf "$OUT_EXP"
  mkdir -p "$OUT_EXP"
  echo "=== [$(date)] v13-attn ${EXP} (4-GPU sharded) ==="
  for s in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES="$s" "$PY" -u experiments/contextpollute_rope_mechanism/run.py "$EXP" \
      --out "$OUT_EXP" --model models/Qwen3-8B \
      --cp-root third_party/Contextpollute --data third_party/Contextpollute/data/test_ood_600.jsonl \
      --bundle results/contextpollute_v4_qwen8b/v4_method_bundle.pt \
      --d3-ckpt results/contextpollute_v7_elegant_qwen8b/d3_listwise_gate.pt \
      --shards 4 --shard "$s" "$@" > "logs/v13_attn_${EXP}_s${s}.log" 2>&1 &
  done
  wait
  "$PY" -u experiments/contextpollute_rope_mechanism/report.py "$OUT_EXP" --plots > "${OUT_EXP}/report.txt" 2>&1 || true
  echo "=== [$(date)] v13-attn ${EXP} DONE ==="
}
run_rm_4gpu mass     --selector d3 --limit 200 --weighted
run_rm_4gpu heads    --selector d3 --limit 100 --weighted --deltas=-4096,4096
run_rm_4gpu position --selector d3 --limit 120
run_rm_4gpu band     --selector d3 --limit 120 --weighted
run_rm_4gpu task     --repeats 16
echo "=== [$(date)] STAGE 2 DONE ==="

echo "=== [$(date)] STAGE 3: v13 16-Exp RoPE Mechanistic Dissection (GPU-accelerated, MAX_SAMPLES=120) ==="
for phase in part1_qwen8b part2_qwen8b part3_qwen8b exp9_cross_model part1_llama8b; do
  echo "=== [$(date)] Starting v13 ${phase} (GPU_IDS=0,1,2,3 MAX_SAMPLES=120) ==="
  GPU_IDS=0,1,2,3 MAX_SAMPLES=120 bash "$SH13" "$phase" > "logs/v13_${phase}.log" 2>&1
  echo "=== [$(date)] Finished v13 ${phase} ==="
done

echo "=== [$(date)] STAGE 4: v12-fixed 4-GPU Sharded P0+P1 (BFCL Hermes 400 + InjecAgent 4-Model Zero-Leak) ==="
for phase in fix_hermes_bfcl_400 injecagent_qwen8b injecagent_qwen4b injecagent_hermes8b injecagent_llama8b; do
  echo "=== [$(date)] Starting v12-fixed ${phase} (GPU_IDS=0,1,2,3) ==="
  AUTO_DOWNLOAD=0 GPU_IDS=0,1,2,3 bash "$SH12" "$phase" > "logs/v12f_${phase}.log" 2>&1
  echo "=== [$(date)] Finished v12-fixed ${phase} ==="
done

echo "=== [$(date)] STAGE 5: v11 AgentDojo 4-Suite Parallel + Remaining v11 Phases ==="
mkdir -p results/contextpollute_v11_agentdojo_qwen8b
for idx_suite in "0:banking" "1:workspace" "2:slack" "3:travel"; do
  g="${idx_suite%%:*}"
  s="${idx_suite##*:}"
  CUDA_VISIBLE_DEVICES="$g" "$ADPY" -u experiments/contextpollute_v11_mechanistic_and_realworld/run_agentdojo_v11_d3_d5.py \
    --model models/Qwen3-8B \
    --bundle results/contextpollute_v4_qwen8b/v4_method_bundle.pt \
    --d3-ckpt results/contextpollute_v7_elegant_qwen8b/d3_listwise_gate.pt \
    --suites "$s" \
    --out "results/contextpollute_v11_agentdojo_qwen8b/agentdojo_v11_${s}.json" \
    > "logs/v11_ad_qwen8b_${s}.log" 2>&1 &
done
wait
for phase in delta_sweep_qwen8b reversible_qwen8b delta_sweep_llama8b clean_causal_qwen4b reversible_qwen4b; do
  echo "=== [$(date)] Starting v11 ${phase} (GPU_IDS=0,1,2,3) ==="
  GPU_IDS=0,1,2,3 bash "$SH11" "$phase" > "logs/v11_${phase}.log" 2>&1
  echo "=== [$(date)] Finished v11 ${phase} ==="
done
echo "=== [$(date)] ALL STAGES 1-5 COMPLETED ==="
