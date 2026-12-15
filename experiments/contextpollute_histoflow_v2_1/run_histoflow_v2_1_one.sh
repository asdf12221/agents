#!/usr/bin/env bash
set -euo pipefail

# Single-Model Launcher for HistoFlow v2.1 (Stage 1 Detector + Stage 2 4-GPU Closed-Loop PVM)
# Usage:
#   bash experiments/contextpollute_histoflow_v2_1/run_histoflow_v2_1_one.sh <MODEL_PATH> <TAG>
# Example:
#   GPU_IDS="0,1,2,3" bash experiments/contextpollute_histoflow_v2_1/run_histoflow_v2_1_one.sh models/Qwen3-8B qwen8b

MODEL="${1:?Usage: $0 <MODEL_PATH> <TAG>}"
TAG="${2:?Usage: $0 <MODEL_PATH> <TAG>}"

PYTHON="${PYTHON:-/home/jingyue/icml2027/.envs/commcp/bin/python}"
GPU_IDS="${GPU_IDS:-4,5,6,7}"
VAL_DATA="${VAL_DATA:-third_party/Contextpollute/data/val.jsonl}"
OOD_DATA="${OOD_DATA:-third_party/Contextpollute/data/test_ood_600.jsonl}"
OUT_DIR="${OUT_DIR:-results/histoflow_v2_1_${TAG}}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4

mkdir -p "${OUT_DIR}"

IFS=',' read -r -a GPUS <<< "${GPU_IDS}"
NUM_SHARDS="${#GPUS[@]}"
FIRST_GPU="${GPUS[0]}"
CKPT_PATH="${OUT_DIR}/histoflow_v2_1_${TAG}_ckpt.pt"

if [[ -f "${CKPT_PATH}" ]]; then
  echo "[Stage 1] Reusing existing checkpoint: ${CKPT_PATH}"
else
  echo "======================================================================"
  echo "[Stage 1] Training HistoFlow v2.1 (Pure Flow-CAD Cal) for ${TAG} on GPU ${FIRST_GPU}"
  echo "======================================================================"
  CUDA_VISIBLE_DEVICES="${FIRST_GPU}" "${PYTHON}" -u "${SCRIPT_DIR}/run_histoflow_v2.py" \
    --val-data "${VAL_DATA}" \
    --ood-data "${OOD_DATA}" \
    --backend hf_attn_dynamics \
    --model "${MODEL}" \
    --pca-dim 16 \
    --epochs 150 \
    --w-origin 0.20 \
    --w-current 0.80 \
    --schema-boost 0.0 \
    --state-boost 0.0 \
    --cf-max-samples 100 \
    --save-ckpt "${CKPT_PATH}" \
    --out-json "${OUT_DIR}/detector_ood600.json" \
    2>&1 | tee "${OUT_DIR}/detector_ood600.log"
fi

echo "======================================================================"
echo "[Stage 2] Closed-Loop HistoFlow-PVM v2.1 for ${TAG} (${NUM_SHARDS} GPUs: ${GPU_IDS})"
echo "======================================================================"
PIDS=()
SHARD_FILES=()
for i in "${!GPUS[@]}"; do
  g="${GPUS[$i]}"
  out_f="${OUT_DIR}/pvm_ood600_shard${i}.jsonl"
  SHARD_FILES+=("${out_f}")
  CUDA_VISIBLE_DEVICES="${g}" "${PYTHON}" "${SCRIPT_DIR}/run_histoflow_pvm_eval.py" \
    --model "${MODEL}" \
    --ckpt "${CKPT_PATH}" \
    --data "${OOD_DATA}" \
    --out "${out_f}" \
    --num-shards "${NUM_SHARDS}" \
    --shard-idx "${i}" \
    --offload-base-kv \
    --resume \
    > "${OUT_DIR}/pvm_ood600_shard${i}.log" 2>&1 &
  PIDS+=("$!")
done

FAIL=0
for pid in "${PIDS[@]}"; do
  if ! wait "${pid}"; then
    FAIL=1
  fi
done
if [[ "${FAIL}" -ne 0 ]]; then
  echo "[ERROR] One or more shards failed for ${TAG}. Check ${OUT_DIR}/pvm_ood600_shard*.log"
  exit 1
fi

cat "${OUT_DIR}"/pvm_ood600_shard*.jsonl > "${OUT_DIR}/pvm_ood600.jsonl"
JOINED_SHARDS="$(IFS=','; echo "${SHARD_FILES[*]}")"
"${PYTHON}" "${SCRIPT_DIR}/run_histoflow_pvm_eval.py" \
  --model "${MODEL}" \
  --ckpt "${CKPT_PATH}" \
  --data "${OOD_DATA}" \
  --out "${JOINED_SHARDS}" \
  --summarize-only \
  2>&1 | tee "${OUT_DIR}/pvm_ood600.summary.txt"

echo "[DONE ${TAG}] Detector: ${OUT_DIR}/detector_ood600.log | PVM: ${OUT_DIR}/pvm_ood600.summary.txt"
