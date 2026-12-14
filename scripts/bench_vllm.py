"""Async streaming concurrency & Prefix Caching benchmark for vLLM OpenAI-compatible serving.

Upgrades in SciGraph v4.0:
--------------------------
1. Fixes single-repeated-prompt bias by adding realistic `--workload` modes:
   - `diverse_scierc`   : 64 distinct real scientific passages from ACL SciERC (no artificial
                          prefix sharing — measures true raw Prefill + Decode throughput).
   - `multi_turn_agent` : Simulates multi-turn SciGraph Agent traffic sharing the long (~1,800-tok)
                          System Prompt + 7 Tool JSON Schemas + 5-Paper Library Context with
                          distinct user follow-up questions — directly quantifies the TTFT &
                          throughput gains of `--enable-prefix-caching`!
   - `synthetic_fixed`  : Legacy v3.0 fixed 512-in / 128-out single prompt for backward comparison.
2. Saves structured JSON metrics (`--out_file`) including TTFT (avg & P50), TPOT, P99 E2E latency,
   and total output throughput (tok/s) across concurrency levels 1 / 8 / 16 / 32.

Usage on AutoDL (RTX 4090):
    # 1) Diverse real-paper throughput (Prefix Cache neutral):
    python scripts/bench_vllm.py --tag "vLLM FP8 Diverse" --workload diverse_scierc --out_file results/bench_vllm_diverse.json

    # 2) Multi-turn Agent workload (compare server started WITHOUT vs WITH --enable-prefix-caching):
    python scripts/bench_vllm.py --tag "vLLM FP8 PrefixCache-OFF" --workload multi_turn_agent --out_file results/bench_prefix_off.json
    python scripts/bench_vllm.py --tag "vLLM FP8 PrefixCache-ON"  --workload multi_turn_agent --out_file results/bench_prefix_on.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import aiohttp

SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPT_DIR.parent


def _load_diverse_prompts(tok: Any, in_tokens: int, count: int = 64) -> List[str]:
    """Build `count` distinct scientific prompts padded/truncated to `in_tokens` without shared prefixes."""
    e2e_path = BASE_DIR / "data" / "e2e_scierc_test.json"
    scierc_path = BASE_DIR / "data" / "scierc_test.json"
    raw_texts: List[str] = []
    if e2e_path.is_file():
        rows = json.loads(e2e_path.read_text(encoding="utf-8"))
        raw_texts = [r["passage"] for r in rows if len(r.get("passage", "")) >= 40]
    elif scierc_path.is_file():
        rows = json.loads(scierc_path.read_text(encoding="utf-8"))
        raw_texts = [r["input"] for r in rows]
    if not raw_texts:
        raw_texts = [f"Unique study #{i}: multi-scale scientific literature extraction benchmark." for i in range(count)]

    prompts: List[str] = []
    for i in range(count):
        # Start each prompt with a unique document header + distinct rotation of passages so Block-0 hashes differ!
        pieces = [f"[Document-ID-{i:04d}] Extract structured scientific triples and methodological findings:\n"]
        for offset in range(18):
            pieces.append(raw_texts[(i * 7 + offset * 13) % len(raw_texts)])
        blob = " ".join(pieces)
        ids = tok.encode(blob, add_special_tokens=False)[:in_tokens]
        prompts.append(tok.decode(ids))
    return prompts


def _load_multi_turn_agent_prompts(tok: Any, count: int = 64) -> Tuple[List[str], int]:
    """Build multi-turn Agent prompts sharing ~1,600-token System + 7-Tool Schema + 5-Paper Library prefix."""
    packs_path = BASE_DIR / "data" / "starter_packs.json"
    papers_ctx = ""
    if packs_path.is_file():
        packs = json.loads(packs_path.read_text(encoding="utf-8"))
        llm_papers = [p for p in packs.get("papers", []) if p.get("pack") == "llm_agent"]
        papers_ctx = "\n\n".join(
            f"[{idx}] Title: {p['title']} ({p['year']}, {p['venue']})\n"
            f"Abstract: {p['abstract']}\nMethod: {p['method']}\nMetrics: {p['metrics']}\n"
            f"Limitations: {'; '.join(p.get('limitations', []))}"
            for idx, p in enumerate(llm_papers, start=1)
        )

    shared_prefix = (
        "<|im_start|>system\n"
        "你是 SciGraph 科研文献分析智能体（支持原生 Function Calling 7 大科研工具规划与句级引用核验）。\n"
        "可用工具定义：1. list_library_papers; 2. search_paper_sections(query, paper_indices, section_category, top_k); "
        "3. compare_selected_papers(paper_indices, aspect); 4. search_arxiv_papers(query, max_results); "
        "5. extract_sci_relation(sentence, head, tail); 6. mine_research_gaps(user_focus, paper_indices); "
        "7. generate_writing_asset(asset_type, topic_hint)。\n"
        "规则：所有结论必须严格锚定下方已选论文证据并标注 [1]..[5] 引用编号，严禁跨文献张冠李戴或编造数字。\n\n"
        f"=== 当前会话已加载的论文库长上下文 ===\n{papers_ctx}\n<|im_end|>\n"
    )
    follow_ups = [
        "请对比 [1] LoRA 与 [2] QLoRA 在线性层覆盖范围与显存开销上的权衡。",
        "为什么 [3] vLLM 在单并发下仍受权重访存带宽制约？配合 FP8 量化如何缓解？",
        "总结 [4] SciERC 的关系类别不均衡局限对大模型微调的影响。",
        "对比 [5] PaperQA2 与本地微调 7B 专家模型协同方案的推理成本差异。",
        "基于 [1][2][3] 的局限性，提炼 2 个适合单卡 24GB 显存验证的开题创新点。",
        "如果把 [1] LoRA 未合并直接在线挂载服务 32 并发请求，会产生什么算子延迟问题？",
        "核查前提：[1] LoRA 论文是否评测过 AVIRIS 高光谱数据集的 PSNR？",
        "请按时间演进脉络串联 [1] 到 [5] 五篇工作的核心技术突破并附规范引用编号。",
    ]
    prefix_len = len(tok.encode(shared_prefix, add_special_tokens=False))
    prompts = []
    for i in range(count):
        q = follow_ups[i % len(follow_ups)]
        turn_suffix = f"<|im_start|>user\n[Turn #{i + 1}] {q}<|im_end|>\n<|im_start|>assistant\n"
        prompts.append(shared_prefix + turn_suffix)
    return prompts, prefix_len


async def send_one(
    session: aiohttp.ClientSession,
    url: str,
    model_name: str,
    prompt: str,
    out_tokens: int,
) -> Tuple[float, float]:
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
        resp.raise_for_status()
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
                        ttft = (time.perf_counter() - t0) * 1000.0
                except Exception:
                    pass
    e2e = time.perf_counter() - t0
    if ttft is None:
        ttft = e2e * 1000.0
    return ttft, e2e


async def run_conc(
    url: str,
    model_name: str,
    prompts: List[str],
    conc: int,
    num_reqs: int,
    out_tokens: int = 128,
) -> Dict[str, float]:
    sem = asyncio.Semaphore(conc)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=300)) as session:
        # Warmup (prime CUDA kernels & prefix cache if enabled on server)
        await asyncio.gather(*[send_one(session, url, model_name, prompts[0], 16) for _ in range(2)])

        async def worker(req_idx: int) -> Tuple[float, float]:
            p = prompts[req_idx % len(prompts)]
            async with sem:
                return await send_one(session, url, model_name, p, out_tokens)

        t_start = time.perf_counter()
        results = await asyncio.gather(*[worker(i) for i in range(num_reqs)])
        wall = time.perf_counter() - t_start

    ttfts = sorted(r[0] for r in results)
    e2es = sorted(r[1] for r in results)
    avg_ttft = sum(ttfts) / len(ttfts)
    p50_ttft = ttfts[len(ttfts) // 2]
    avg_e2e = sum(e2es) / len(e2es)
    p99_e2e = e2es[min(len(e2es) - 1, int(len(e2es) * 0.99))]
    tpot = max(0.1, (avg_e2e * 1000.0 - avg_ttft) / max(1, out_tokens - 1))
    throughput = (num_reqs * out_tokens) / wall
    return {
        "concurrency": conc,
        "num_requests": num_reqs,
        "throughput_tok_s": round(throughput, 1),
        "avg_ttft_ms": round(avg_ttft, 1),
        "p50_ttft_ms": round(p50_ttft, 1),
        "tpot_ms": round(tpot, 2),
        "p99_latency_s": round(p99_e2e, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark vLLM serving concurrency & Prefix Caching")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--model_path", default="/root/autodl-tmp/models/Qwen2.5-7B-Instruct")
    parser.add_argument("--served_model", default="", help="Model ID passed in JSON payload (defaults to --model_path)")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--workload",
        default="diverse_scierc",
        choices=["diverse_scierc", "multi_turn_agent", "synthetic_fixed"],
        help="Prompt distribution mode",
    )
    parser.add_argument("--in_tokens", type=int, default=512)
    parser.add_argument("--out_tokens", type=int, default=128)
    parser.add_argument("--out_file", default="")
    args = parser.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model_path, local_files_only=Path(args.model_path).exists())
    served_name = args.served_model or args.model_path
    shared_prefix_tokens = 0

    if args.workload == "diverse_scierc":
        prompts = _load_diverse_prompts(tok, args.in_tokens, count=64)
        w_desc = f"64 distinct SciERC prompts ({args.in_tokens} in / {args.out_tokens} out, zero shared prefix)"
    elif args.workload == "multi_turn_agent":
        prompts, shared_prefix_tokens = _load_multi_turn_agent_prompts(tok, count=64)
        w_desc = f"Multi-Turn Agent (~{shared_prefix_tokens} shared prefix tok + diverse user turns / {args.out_tokens} out)"
    else:
        base_text = (
            "In this paper, a novel method to learn intrinsic object structure for robust visual tracking "
            "is proposed and evaluated on multiple scientific benchmarks. "
        )
        p0 = tok.decode(tok.encode(base_text * 40, add_special_tokens=False)[: args.in_tokens])
        prompts = [p0]
        w_desc = f"Legacy single repeated prompt ({args.in_tokens} in / {args.out_tokens} out)"

    url = f"http://127.0.0.1:{args.port}/v1/completions"
    rows: List[Dict[str, Any]] = []
    print(f"\n====== {args.tag} | Workload: {w_desc} ======")
    for conc, nreq in [(1, 8), (8, 16), (16, 32), (32, 64)]:
        metrics = asyncio.run(run_conc(url, served_name, prompts, conc, nreq, args.out_tokens))
        rows.append(metrics)
        print(
            f"{args.tag} | conc={conc:2d} | throughput: {metrics['throughput_tok_s']:7.1f} tok/s | "
            f"TTFT(avg/p50): {metrics['avg_ttft_ms']:6.1f}/{metrics['p50_ttft_ms']:5.1f} ms | "
            f"TPOT: {metrics['tpot_ms']:5.2f} ms | P99: {metrics['p99_latency_s']:5.2f} s"
        )

    if args.out_file:
        out_p = Path(args.out_file)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(
            json.dumps(
                {
                    "tag": args.tag,
                    "workload": args.workload,
                    "shared_prefix_tokens": shared_prefix_tokens,
                    "in_tokens": args.in_tokens,
                    "out_tokens": args.out_tokens,
                    "results": rows,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"Saved benchmark JSON to: {out_p}")


if __name__ == "__main__":
    main()
