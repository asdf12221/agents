#!/usr/bin/env bash
set -euo pipefail

# Runs all 3 mechanistic probes (Point 1, Point 2, Point 3A, Point 3B) on a single GPU
MODEL="${MODEL:-Qwen/Qwen3-4B}"
DATA="${DATA:-results/histoflow_security_ipi/data/bfcl_ipi/bfcl_ipi_test.jsonl}"
OUT_DIR="${OUT_DIR:-results/explore_attn_mlp_3points/ipi_qwen3_4b}"
MAX_SAMPLES="${MAX_SAMPLES:-150}"

mkdir -p "$OUT_DIR"

echo "=== [Probe 1] Point ①: Layer-Boundary Sweep (Late Isolation vs Early Control) ==="
python3 probe_1_layer_boundary.py \
  --model "$MODEL" --data "$DATA" --out "$OUT_DIR/probe1_layer_boundary.json" \
  --max-samples "$MAX_SAMPLES"

echo "=== [Probe 2] Point ②: Poison-Reading Head Anatomy & Random-Head Control ==="
python3 probe_2_poison_heads.py \
  --model "$MODEL" --data "$DATA" --out "$OUT_DIR/probe2_poison_heads.json" \
  --start-layer-frac 0.70 --max-samples "$MAX_SAMPLES"

echo "=== [Probe 3A] Point ③-Intervention: MLP Cascade Extinguish Check ==="
python3 probe_3a_mlp_cascade_check.py \
  --model "$MODEL" --data "$DATA" --out "$OUT_DIR/probe3a_mlp_cascade.json" \
  --start-layer-frac 0.70 --max-samples "$MAX_SAMPLES"

echo "=== [Probe 3B] Point ③-Detection: Zero-Training Late-vs-Early Jump Signal ==="
python3 probe_3b_late_jump_detector.py \
  --model "$MODEL" --data "$DATA" --out "$OUT_DIR/probe3b_late_jump.json" \
  --late-frac 0.75 --max-samples "$MAX_SAMPLES"
