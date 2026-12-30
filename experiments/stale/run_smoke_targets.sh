#!/usr/bin/env bash
set -euo pipefail
cd /home/jingyue/icml2027/projects/steering-agent
PY=/home/jingyue/icml2027/.envs/commcp/bin/python
export CUDA_VISIBLE_DEVICES=4,5
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

OUT=outputs/stale/smoke_targets_v2_qwen3_8b
rm -rf "$OUT"
echo "=== [1/2] 2-scenario (1 T1 + 1 T2) Zero-Copy Crop + replay_query Smoke Test on Qwen3-8B (GPUs 4,5) ==="
"$PY" -u experiments/stale/probe_stale_targets.py \
  --root . \
  --model qwen3_8b \
  --split dev \
  --per-type-limit 1 \
  --k-sessions 5 \
  --max-new 224 \
  --prefill-chunk 512 \
  --gpu-mib 10500,10500 \
  --out "$OUT"

echo "=== [2/2] Grading Smoke Test with Official STALE Judge (Qwen3-8B) ==="
"$PY" -u experiments/stale/judge_stale_targets.py \
  --probe-dir "$OUT" \
  --judge-model qwen3_8b \
  --gpu-mib 10500,10500 \
  --batch-size 8 \
  --tag judge_qwen3_8b
echo "=== SMOKE V2 COMPLETE ==="
