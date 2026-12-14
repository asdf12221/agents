#!/usr/bin/env bash
# Run HistoFlow v1 on ContextPollute (val.jsonl -> blind OOD-600)
# Stage A: Fast CPU lightweight backend (~10-20s) to verify pipeline & baselines immediately
# Stage B: Frozen Qwen3-8B centered hidden-state backend on 1 GPU (CUDA_VISIBLE_DEVICES=4)
set -euo pipefail

export PYTHON="${PYTHON:-/home/jingyue/icml2027/.envs/commcp/bin/python}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

VAL_DATA="${VAL_DATA:-third_party/Contextpollute/data/val.jsonl}"
OOD_DATA="${OOD_DATA:-third_party/Contextpollute/data/test_ood_600.jsonl}"
MODEL="${MODEL:-models/Qwen3-8B}"
GPU_ID="${GPU_ID:-4}"
OUT_DIR="${OUT_DIR:-results/histoflow_v1}"

mkdir -p "$OUT_DIR"

echo "============================================================"
echo "[1/2] HistoFlow v1 — Lightweight Backend (Structure + Hash-PCA, GPU ${GPU_ID})"
echo "============================================================"
CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON" -u experiments/contextpollute_histoflow_v1/run_histoflow_v1.py \
  --val-data "$VAL_DATA" \
  --ood-data "$OOD_DATA" \
  --backend lightweight \
  --pca-dim 16 \
  --epochs 150 \
  --k-z 16 \
  --k-t 8 \
  --device cuda \
  --out-json "$OUT_DIR/lightweight_ood600.json" \
  | tee "$OUT_DIR/lightweight_ood600.log"

echo "============================================================"
echo "[2/2] HistoFlow v1 — Frozen Qwen3-8B Centered Hidden Backend (GPU ${GPU_ID})"
echo "============================================================"
CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON" -u experiments/contextpollute_histoflow_v1/run_histoflow_v1.py \
  --val-data "$VAL_DATA" \
  --ood-data "$OOD_DATA" \
  --backend hf_hidden \
  --model "$MODEL" \
  --hf-layer-idx -4 \
  --pca-dim 16 \
  --epochs 150 \
  --k-z 16 \
  --k-t 8 \
  --device cuda \
  --out-json "$OUT_DIR/qwen8b_hidden_ood600.json" \
  | tee "$OUT_DIR/qwen8b_hidden_ood600.log"

echo "[DONE] Results saved under ${OUT_DIR}/"
