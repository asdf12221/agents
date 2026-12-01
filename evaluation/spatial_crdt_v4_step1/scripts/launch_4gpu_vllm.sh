#!/usr/bin/env bash
# Strictly <= 4 GPU vLLM server + SpatialCRDT evaluation launcher for 4x RTX 4090.
set -euo pipefail

GPUS="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
IFS=',' read -ra GPU_ARR <<< "${GPUS}"
if (( ${#GPU_ARR[@]} > 4 )); then
  echo "ERROR: Hardware budget strictly limits usage to at most 4 GPUs (got ${#GPU_ARR[@]}: ${GPUS})." >&2
  exit 1
fi

MODEL="${MODEL:-Qwen/Qwen3-VL-8B-Instruct}"
PORT="${PORT:-8000}"
TP_SIZE="${TP_SIZE:-2}"
if (( TP_SIZE > ${#GPU_ARR[@]} )); then
  TP_SIZE="${#GPU_ARR[@]}"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

echo "[SpatialCRDT] Launching vLLM server on GPUs=${GPUS} (TP=${TP_SIZE}) for ${MODEL} on port ${PORT}..."
CUDA_VISIBLE_DEVICES="${GPUS}" vllm serve "${MODEL}" \
  --tensor-parallel-size "${TP_SIZE}" \
  --port "${PORT}" \
  --dtype bfloat16 \
  --max-model-len 16384 \
  --gpu-memory-utilization 0.88 \
  --limit-mm-per-prompt '{"image": 8}' \
  > "${PKG_ROOT}/vllm_server.log" 2>&1 &

VLLM_PID=$!
trap 'echo "[SpatialCRDT] Stopping vLLM server (PID ${VLLM_PID})..."; kill "${VLLM_PID}" 2>/dev/null || true' EXIT

# Wait until vLLM health endpoint responds
for i in $(seq 1 90); do
  if curl -s "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    echo "[SpatialCRDT] vLLM server is ready."
    break
  fi
  sleep 2
done

# Forward any extra CLI args directly to run_eval.py
python3 "${SCRIPT_DIR}/run_eval.py" \
  --backend vllm \
  --model "${MODEL}" \
  --base-url "http://127.0.0.1:${PORT}/v1" \
  "$@"
