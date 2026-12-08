"""Baseline single-stream inference benchmark using native PyTorch Transformers (BF16).

Protocol: 512 input tokens / 128 output tokens, greedy decoding (do_sample=False).
"""

import argparse
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description="Benchmark native Transformers BF16 latency & throughput")
    parser.add_argument("--model_path", default="/root/autodl-tmp/models/Qwen2.5-7B-SciERC-Merged")
    parser.add_argument("--in_tokens", type=int, default=512)
    parser.add_argument("--out_tokens", type=int, default=128)
    parser.add_argument("--runs", type=int, default=8)
    args = parser.parse_args()

    print(f"\nBenchmarking Transformers BF16 baseline (conc=1, {args.in_tokens} in / {args.out_tokens} out)...")
    tok = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForCausalLM.from_pretrained(args.model_path, torch_dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    base_text = (
        "In this paper, a novel method to learn intrinsic object structure for robust visual tracking "
        "is proposed and evaluated on multiple scientific benchmarks. "
    )
    ids = tok.encode(base_text * 40, add_special_tokens=False)[: args.in_tokens]
    input_ids = torch.tensor([ids], device="cuda")
    attn_mask = torch.ones_like(input_ids)

    # Warmup
    for _ in range(2):
        with torch.no_grad():
            model.generate(
                input_ids,
                attention_mask=attn_mask,
                min_new_tokens=16,
                max_new_tokens=16,
                do_sample=False,
                pad_token_id=tok.eos_token_id,
            )
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    # Measure TTFT
    ttfts = []
    for _ in range(5):
        t0 = time.perf_counter()
        with torch.no_grad():
            model.generate(
                input_ids,
                attention_mask=attn_mask,
                min_new_tokens=1,
                max_new_tokens=1,
                do_sample=False,
                pad_token_id=tok.eos_token_id,
            )
        torch.cuda.synchronize()
        ttfts.append((time.perf_counter() - t0) * 1000)

    # Measure full generation
    latencies = []
    for _ in range(args.runs):
        t0 = time.perf_counter()
        with torch.no_grad():
            model.generate(
                input_ids,
                attention_mask=attn_mask,
                min_new_tokens=args.out_tokens,
                max_new_tokens=args.out_tokens,
                do_sample=False,
                pad_token_id=tok.eos_token_id,
            )
        torch.cuda.synchronize()
        latencies.append(time.perf_counter() - t0)

    avg_ttft = sum(ttfts) / len(ttfts)
    avg_lat = sum(latencies) / len(latencies)
    p99_lat = sorted(latencies)[-1]
    tpot = (avg_lat * 1000 - avg_ttft) / max(1, args.out_tokens - 1)
    throughput = args.out_tokens / avg_lat
    peak_mem = torch.cuda.max_memory_allocated() / (1024**3)

    print(
        f"Transformers BF16 | conc=1 | throughput: {throughput:.1f} tok/s | "
        f"TTFT: {avg_ttft:.1f} ms | TPOT: {tpot:.1f} ms | P99: {p99_lat:.2f} s | peak VRAM: {peak_mem:.2f} GB"
    )


if __name__ == "__main__":
    main()
