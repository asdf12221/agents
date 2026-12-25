#!/usr/bin/env bash
set -euo pipefail

# Example GPU runner for Stages 1, 2, and 3 (Small-model-first: Qwen3-4B / Llama-3.2-3B)
MODEL="${MODEL:-Qwen/Qwen3-4B}"
DATA="${DATA:-data/test_ood_600.jsonl}"
OUT_DIR="${OUT_DIR:-results/attn_mlp_rebalance/qwen3_4b}"
MAX_SAMPLES="${MAX_SAMPLES:-200}"

echo "=== [1/2] Stage 1: Attention-MLP Opposition Mechanism Probe (Kill Gate) ==="
python3 stage1_probe_opposition.py \
  --model "$MODEL" \
  --data "$DATA" \
  --out-dir "$OUT_DIR/stage1" \
  --max-samples "$MAX_SAMPLES"

echo "=== [2/2] Stage 2/3: Opposition-Projected MLP Damping vs Controls & Hard KV Mask ==="
python3 stage2_eval_rebalance.py \
  --model "$MODEL" \
  --data "$DATA" \
  --out "$OUT_DIR/stage2_rebalance.json" \
  --arms "vanilla,opp_damping,uniform_mlp_damping,random_dir_control,reverse_sign_control,attn_boost,hard_kv_mask" \
  --start-layer-frac 0.65 \
  --end-layer-frac 1.00 \
  --gamma 1.0 \
  --alpha 0.30 \
  --beta 0.30 \
  --max-samples "$MAX_SAMPLES"
