import argparse
import asyncio
import json
import time
import aiohttp
from transformers import AutoTokenizer

MODEL_PATH = "/root/autodl-tmp/models/Qwen2.5-7B-SciERC-Merged"

async def send_one(session, url, model_name, prompt, out_tokens):
    payload = {
        "model": model_name,
        "prompt": prompt,
        "max_tokens": out_tokens,
        "temperature": 0.0,
        "ignore_eos": True,
        "stream": True,
    }
    t0 = time.perf_counter()
    ttft = None
    async with session.post(url, json=payload) as resp:
        async for raw in resp.content:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            if ttft is None:
                try:
                    obj = json.loads(data)
                    if obj["choices"][0].get("text"):
                        ttft = (time.perf_counter() - t0) * 1000
                except Exception:
                    pass
    e2e = time.perf_counter() - t0
    if ttft is None:
        ttft = e2e * 1000
    return ttft, e2e

async def run_conc(url, model_name, prompt, conc, num_reqs, out_tokens=128):
    sem = asyncio.Semaphore(conc)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=300)) as session:
        # 预热 2 次
        await asyncio.gather(*[send_one(session, url, model_name, prompt, 16) for _ in range(2)])

        async def worker():
            async with sem:
                return await send_one(session, url, model_name, prompt, out_tokens)

        t_start = time.perf_counter()
        results = await asyncio.gather(*[worker() for _ in range(num_reqs)])
        wall = time.perf_counter() - t_start

    ttfts = [r[0] for r in results]
    e2es = sorted([r[1] for r in results])
    avg_ttft = sum(ttfts) / len(ttfts)
    avg_e2e = sum(e2es) / len(e2es)
    p99_e2e = e2es[min(len(e2es) - 1, int(len(e2es) * 0.99))]
    tpot = max(0.1, (avg_e2e * 1000 - avg_ttft) / (out_tokens - 1))
    throughput = (num_reqs * out_tokens) / wall
    return throughput, avg_ttft, tpot, p99_e2e

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    tok = AutoTokenizer.from_pretrained(MODEL_PATH)
    base_text = "In this paper, a novel method to learn intrinsic object structure for robust visual tracking is proposed and evaluated on multiple scientific benchmarks. "
    prompt = tok.decode(tok.encode(base_text * 40, add_special_tokens=False)[:512])
    url = f"http://127.0.0.1:{args.port}/v1/completions"

    print(f"\n====== {args.tag} 压测结果 (512 in / 128 out) ======")
    for conc, nreq in [(1, 8), (8, 16), (16, 32), (32, 64)]:
        thr, ttft, tpot, p99 = asyncio.run(run_conc(url, MODEL_PATH, prompt, conc, nreq))
        print(f"{args.tag} | 并发={conc:2d} | 总吞吐: {thr:7.1f} tok/s | TTFT: {ttft:6.1f} ms | TPOT: {tpot:5.1f} ms | P99: {p99:5.2f} s")

if __name__ == "__main__":
    main()
