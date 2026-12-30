#!/usr/bin/env bash
set -euo pipefail
cd /home/jingyue/icml2027/projects/steering-agent
PY=/home/jingyue/icml2027/.envs/commcp/bin/python
export CUDA_VISIBLE_DEVICES=4,5
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

OUT=outputs/stale/targets_dev20_qwen3_8b
echo "=== [Qwen3-8B] Running 20-scenario (10 T1 + 10 T2 = 60 STALE + 24 Valid-Control queries) Target-Content & Post-Processing Probe ==="
"$PY" -u experiments/stale/probe_stale_targets.py \
  --root . \
  --model qwen3_8b \
  --split dev \
  --per-type-limit 10 \
  --valid-control-limit 8 \
  --k-sessions 5 \
  --max-new 192 \
  --prefill-chunk 512 \
  --gpu-mib 10500,10500 \
  --resume \
  --out "$OUT"

echo "=== [Qwen3-8B] Grading with Official STALE Judge (Qwen3-8B) ==="
"$PY" -u experiments/stale/judge_stale_targets.py \
  --probe-dir "$OUT" \
  --judge-model qwen3_8b \
  --gpu-mib 10500,10500 \
  --batch-size 8 \
  --tag judge_qwen3_8b
echo "=== [Qwen3-8B] COMPLETE ==="
