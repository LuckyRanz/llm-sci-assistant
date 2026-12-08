#!/usr/bin/env bash
# One-click AutoDL (RTX 4090 24 GiB) launcher for vLLM FP8 + SciGraph v3.0 Web UI.
# Usage:
#   chmod +x start_autodl.sh
#   MODEL_PATH=/root/autodl-tmp/models/Qwen2.5-7B-SciERC-Merged ./start_autodl.sh

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

MODEL_PATH="${MODEL_PATH:-/root/autodl-tmp/models/Qwen2.5-7B-SciERC-Merged}"
VLLM_VENV="${VLLM_VENV:-/root/autodl-tmp/venv_vllm}"
VLLM_PORT="${VLLM_PORT:-8000}"
WEB_PORT="${SCI_PORT:-6006}"
GPU_UTIL="${GPU_UTIL:-0.90}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"

# Workaround for CUDA 12.1 FlashInfer JIT sampler compilation conflict on RTX 4090
export VLLM_USE_FLASHINFER_SAMPLER=0

if [ -d "$MODEL_PATH" ]; then
  if curl -sf "http://127.0.0.1:${VLLM_PORT}/health" >/dev/null 2>&1; then
    echo "[vLLM] Already running on port ${VLLM_PORT}."
  else
    echo "[vLLM] Launching FP8 server for ${MODEL_PATH} on port ${VLLM_PORT}..."
    VLLM_BIN="vllm"
    if [ -x "${VLLM_VENV}/bin/vllm" ]; then
      VLLM_BIN="${VLLM_VENV}/bin/vllm"
    fi
    nohup "$VLLM_BIN" serve "$MODEL_PATH" \
      --host 127.0.0.1 \
      --port "$VLLM_PORT" \
      --quantization fp8 \
      --dtype auto \
      --max-model-len "$MAX_MODEL_LEN" \
      --gpu-memory-utilization "$GPU_UTIL" \
      --attention-backend FLASH_ATTN \
      > "${ROOT_DIR}/vllm_fp8.log" 2>&1 &

    echo -n "[vLLM] Waiting for /health"
    for _ in $(seq 1 90); do
      if curl -sf "http://127.0.0.1:${VLLM_PORT}/health" >/dev/null 2>&1; then
        echo " OK!"
        break
      fi
      echo -n "."
      sleep 2
    done
  fi
  export SCI_MODE="${SCI_MODE:-auto}"
  export SCI_API_URL="http://127.0.0.1:${VLLM_PORT}/v1/chat/completions"
  export SCI_API_KEY="EMPTY"
  export SCI_MODEL_NAME="$MODEL_PATH"
else
  echo "[INFO] Merged model directory not found at ${MODEL_PATH}."
  echo "[INFO] Starting SciGraph Web UI in cloud-API / offline demo mode."
fi

export SCI_HOST="${SCI_HOST:-0.0.0.0}"
export SCI_PORT="$WEB_PORT"

echo "[Web] Starting SciGraph v3.0 on http://0.0.0.0:${WEB_PORT}/ ..."
exec python scripts/web_server.py
