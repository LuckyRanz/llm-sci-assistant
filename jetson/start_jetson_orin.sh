#!/usr/bin/env bash
# One-Click Standalone Offline Launcher for NVIDIA Jetson Orin NX 16GB (ARM64, Ampere SM 8.7)
#
# Runs 100% locally with ZERO external third-party API calls:
#   1. `llama-server` (CUDA SM 8.7) serving `scigraph-qwen2.5-7b-grpo-q4_k_m.gguf`
#      with `--jinja` (Native Qwen2.5 Tool Calling), `--cache-reuse 256` (Prefix KV Reuse),
#      and `-ctk q8_0 -ctv q8_0` (8-bit KV Cache for 16GB Unified Memory efficiency).
#   2. Local Four-Stage Hybrid RAG (`Okapi BM25` + `BAAI/bge-m3` + `Script-Aware RRF` + `bge-reranker-v2-m3`).
#   3. SciGraph Web Workbench at http://0.0.0.0:6006 (supports LAN browser access & SSE streaming).
#
# Usage on Jetson Orin NX 16GB:
#   GGUF_PATH=~/models/scigraph-qwen2.5-7b-grpo-q4_k_m.gguf bash jetson/start_jetson_orin.sh

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GGUF_PATH="${GGUF_PATH:-$HOME/models/scigraph-qwen2.5-7b-grpo-q4_k_m.gguf}"
BGE_EMBED_DIR="${BGE_EMBED_DIR:-$HOME/models/bge-m3}"
BGE_RERANK_DIR="${BGE_RERANK_DIR:-$HOME/models/bge-reranker-v2-m3}"
LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-$HOME/llama.cpp}"
LLM_PORT="${LLM_PORT:-8000}"
WEB_PORT="${SCI_PORT:-6006}"
CTX_SIZE="${CTX_SIZE:-8192}"

if [[ ! -f "$GGUF_PATH" ]]; then
    echo "ERROR: GGUF model file not found at: $GGUF_PATH" >&2
    echo "Set GGUF_PATH=/path/to/scigraph-qwen2.5-7b-grpo-q4_k_m.gguf" >&2
    exit 1
fi

# 1. Build CUDA-accelerated llama-server for Orin Ampere (SM 8.7) if not already compiled
LLAMA_SERVER_BIN="$LLAMA_CPP_DIR/build/bin/llama-server"
if [[ ! -x "$LLAMA_SERVER_BIN" ]]; then
    echo "[Jetson Setup] Compiling llama.cpp with CUDA SM 8.7 (Orin NX Tensor Cores)..."
    if [[ ! -d "$LLAMA_CPP_DIR" ]]; then
        git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "$LLAMA_CPP_DIR"
    fi
    cmake -B "$LLAMA_CPP_DIR/build" -S "$LLAMA_CPP_DIR" \
        -DGGML_CUDA=ON \
        -DCMAKE_CUDA_ARCHITECTURES=87 \
        -DLLAMA_CURL=OFF
    cmake --build "$LLAMA_CPP_DIR/build" --target llama-server -j"$(nproc)"
fi

mkdir -p "$PROJECT_DIR/runs"

# 2. Launch llama-server on loopback:8000 with Native Tool Calling (--jinja) & Prefix Cache Reuse
echo "[1/2] Starting CUDA llama-server on 127.0.0.1:$LLM_PORT ($(basename "$GGUF_PATH"))..."
"$LLAMA_SERVER_BIN" \
    --model "$GGUF_PATH" \
    --alias "scigraph-qwen2.5-7b-grpo" \
    --host 127.0.0.1 \
    --port "$LLM_PORT" \
    --n-gpu-layers 99 \
    --ctx-size "$CTX_SIZE" \
    --cache-type-k q8_0 \
    --cache-type-v q8_0 \
    --cache-reuse 256 \
    --jinja \
    --flash-attn \
    > "$PROJECT_DIR/runs/jetson_llama_server.log" 2>&1 &
LLM_PID=$!
trap 'kill $LLM_PID 2>/dev/null || true' EXIT

echo "Waiting for Jetson llama-server /health readiness..."
for _ in $(seq 1 90); do
    if curl -fsS "http://127.0.0.1:$LLM_PORT/health" >/dev/null 2>&1; then
        echo "llama-server is READY (PID=$LLM_PID)!"
        break
    fi
    sleep 1
done

# 3. Configure 100% offline local environment (auto-enable local BGE-M3 + Reranker if downloaded)
export SCI_MODE="vllm"
export SCI_API_URL="http://127.0.0.1:$LLM_PORT/v1/chat/completions"
export SCI_API_KEY="EMPTY"
export SCI_MODEL_NAME="scigraph-qwen2.5-7b-grpo"
export SCI_HOST="0.0.0.0"
export SCI_PORT="$WEB_PORT"
export HF_HUB_OFFLINE=1

if [[ -d "$BGE_EMBED_DIR" ]]; then
    export SCI_USE_NEURAL_EMBED="1"
    export SCI_EMBED_MODEL="$BGE_EMBED_DIR"
    echo "[Hybrid RAG] Local neural bi-encoder enabled: $BGE_EMBED_DIR"
fi
if [[ -d "$BGE_RERANK_DIR" ]]; then
    export SCI_USE_NEURAL_RERANK="1"
    export SCI_RERANK_MODEL="$BGE_RERANK_DIR"
    echo "[Hybrid RAG] Local neural cross-encoder reranker enabled: $BGE_RERANK_DIR"
fi

echo "[2/2] Launching SciGraph Offline Workbench at http://0.0.0.0:$WEB_PORT ..."
cd "$PROJECT_DIR"
python3 scripts/web_server.py
