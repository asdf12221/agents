#!/usr/bin/env bash
set -euo pipefail
cd /home/jingyue/icml2027/projects/steering-agent
PY=/home/jingyue/icml2027/.envs/commcp/bin/python
export CUDA_VISIBLE_DEVICES=6
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "=== [Qwen3-8B | GPU 6] Part 1/2: Deconfounded Bit-Exact HistoFlow Audit (dev80: 40 T1 + 40 T2) ==="
"$PY" -u experiments/stale/probe_histoflow_deconfounded.py \
  --root . \
  --model qwen3_8b \
  --per-type-limit 40 \
  --k-sessions 5 \
  --prefill-chunk 1024 \
  --device cuda:0 \
  --dims dim3_query,dim1_query \
  --out outputs/stale/deconf_histoflow_dev80_qwen3_8b

echo "=== [Qwen3-8B | GPU 6] Part 2/2: Deconfounded IPA-Primary Repair & Oracle Decomposition (dev30) ==="
"$PY" -u experiments/stale/probe_ipa_decomp.py \
  --root . \
  --model qwen3_8b \
  --judge-model qwen3_8b \
  --per-type-limit 15 \
  --k-sessions 5 \
  --max-new 192 \
  --device cuda:0 \
  --resume \
  --out outputs/stale/deconf_ipa_dev30_qwen3_8b

echo "=== [Qwen3-8B] ALL DECONFOUNDED EXPERIMENTS COMPLETE ==="
