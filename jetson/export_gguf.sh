#!/usr/bin/env bash
# Merge the winning Stage-4 GRPO (or SFT) LoRA adapter into Qwen2.5-7B and quantize
# into GGUF Q8_0 (~7.6 GiB) and Q4_K_M (~4.4 GiB) for 16GB NVIDIA Jetson Orin NX.
#
# Run on AutoDL (fast x86 SSD/CPU) OR directly on Jetson Orin NX 16GB:
#   bash jetson/export_gguf.sh \
#       /root/autodl-tmp/scigraph-stage4/runs/stage4/merged_sft \
#       /root/autodl-tmp/scigraph-stage4/runs/stage4/grpo \
#       /root/autodl-tmp/scigraph-gguf

set -euo pipefail

MERGED_SFT_DIR="${1:-/root/autodl-tmp/scigraph-stage4/runs/stage4/merged_sft}"
GRPO_ADAPTER_DIR="${2:-/root/autodl-tmp/scigraph-stage4/runs/stage4/grpo}"
OUT_DIR="${3:-/root/autodl-tmp/scigraph-gguf}"
LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-/root/autodl-tmp/llama.cpp}"

mkdir -p "$OUT_DIR"
FINAL_HF_DIR="$OUT_DIR/SciGraph-Qwen2.5-7B-GRPO-HF"

PY_BIN="${PY_BIN:-python3}"
if [[ -x "/root/scigraph-venv/bin/python" ]]; then
    PY_BIN="/root/scigraph-venv/bin/python"
fi

echo "[1/4] Merging GRPO LoRA adapter into Merged-SFT 7B checkpoint..."
"$PY_BIN" - "$MERGED_SFT_DIR" "$GRPO_ADAPTER_DIR" "$FINAL_HF_DIR" <<'PY'
import sys, torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_dir, adapter_dir, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]
out_p = Path(out_dir)
if (out_p / "config.json").is_file():
    print("Merged HF checkpoint already exists at:", out_p)
    sys.exit(0)

tok = AutoTokenizer.from_pretrained(base_dir, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(base_dir, torch_dtype=torch.bfloat16, device_map="cpu", local_files_only=True)
if Path(adapter_dir).is_dir() and (Path(adapter_dir) / "adapter_config.json").is_file():
    print("Applying GRPO adapter:", adapter_dir)
    model = PeftModel.from_pretrained(model, adapter_dir)
    model = model.merge_and_unload()
out_p.mkdir(parents=True, exist_ok=True)
model.save_pretrained(out_p, safe_serialization=True)
tok.save_pretrained(out_p)
print("Saved merged 7B HF weights to:", out_p)
PY

echo "[2/4] Preparing llama.cpp GGUF converter & quantizer..."
if [[ ! -d "$LLAMA_CPP_DIR" ]]; then
    git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "$LLAMA_CPP_DIR"
fi
cmake -B "$LLAMA_CPP_DIR/build" -S "$LLAMA_CPP_DIR" -DGGML_CUDA=OFF
cmake --build "$LLAMA_CPP_DIR/build" --target llama-quantize -j"$(nproc)"

FP16_GGUF="$OUT_DIR/scigraph-qwen2.5-7b-grpo-f16.gguf"
Q8_GGUF="$OUT_DIR/scigraph-qwen2.5-7b-grpo-q8_0.gguf"
Q4_GGUF="$OUT_DIR/scigraph-qwen2.5-7b-grpo-q4_k_m.gguf"

echo "[3/4] Converting HF -> FP16 GGUF..."
PYTHONPATH="$LLAMA_CPP_DIR/gguf-py:${PYTHONPATH:-}" "$PY_BIN" "$LLAMA_CPP_DIR/convert_hf_to_gguf.py" "$FINAL_HF_DIR" --outfile "$FP16_GGUF" --outtype f16

echo "[4/4] Quantizing to Q4_K_M (~4.4 GiB edge main) and Q8_0 (~7.6 GiB lossless reference)..."
"$LLAMA_CPP_DIR/build/bin/llama-quantize" "$FP16_GGUF" "$Q4_GGUF" Q4_K_M
"$LLAMA_CPP_DIR/build/bin/llama-quantize" "$FP16_GGUF" "$Q8_GGUF" Q8_0

# Remove intermediate 15GB FP16 GGUF to save disk space
rm -f "$FP16_GGUF"
ls -lh "$Q4_GGUF" "$Q8_GGUF"
echo "Done! Copy $Q4_GGUF (and optional $Q8_GGUF) to your 16GB Jetson Orin NX."
