"""Reproducible 4-Stage Hybrid RAG Retrieval Ablation Evaluator.

Evaluates 4 retrieval configurations on `data/rag_eval_benchmark.json` (64 queries
across 4 realistic scientific categories) against a fine-grained ~265-chunk scientific
corpus (13 starter papers split into 5 distinct section chunks each + 200 real English
scientific distractor passages from ACL SciERC):

    1. `bm25`          : Stage-1A Sparse Lexical Okapi BM25 only
    2. `dense`         : Stage-1B Dense Semantic Vector only
    3. `hybrid_rrf`    : Stage-2 Reciprocal Rank Fusion (BM25 + Dense, k=60)
    4. `hybrid_rerank` : Stage-3 Hybrid RRF (Top-15) + Cross-Interaction Reranker

Metrics computed:
    - Recall@1, Recall@3, Recall@5 (exact chunk-level hit rate)
    - MRR@5 (Mean Reciprocal Rank)
    - NDCG@5 (Normalized Discounted Cumulative Gain, with 1.0 for exact section chunk
      and 0.25 partial relevance for retrieving a sibling chunk of the exact paper)
    - Average query latency (ms)

Usage:
    python scripts/eval_rag_ablation.py --out_file results/rag_ablation_metrics.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import sys
from collections import Counter
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Dict, List

SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from hybrid_retriever import HAS_SENTENCE_TRANSFORMERS, HybridRetrievalEngine  # noqa: E402


def build_eval_corpus(data_dir: Path, max_distractors: int = 200) -> List[Dict[str, Any]]:
    """Construct a realistic fine-grained passage pool without cross-field leakage."""
    packs_raw = json.loads((data_dir / "starter_packs.json").read_text(encoding="utf-8"))
    chunks: List[Dict[str, Any]] = []

    for cite, p in enumerate(packs_raw["papers"], start=1):
        pid = p["id"]
        # 1. Pure English Abstract chunk (no Chinese summary attached, simulating raw English PDF/arXiv import!)
        chunks.append(
            {
                "chunk_id": f"{pid}::en_abstract",
                "cite": cite,
                "paper_id": pid,
                "title": p["title"],
                "title_zh": "",
                "section": "Abstract",
                "category": "abstract",
                "text": p["abstract"],
            }
        )
        # 2. Problem & Motivation chunk
        chunks.append(
            {
                "chunk_id": f"{pid}::problem",
                "cite": cite,
                "paper_id": pid,
                "title": p["title"],
                "title_zh": p.get("title_zh", ""),
                "section": "研究痛点",
                "category": "intro",
                "text": p.get("problem", ""),
            }
        )
        # 3. Core Method & Modules chunk
        mods = ", ".join(p.get("modules") or [])
        chunks.append(
            {
                "chunk_id": f"{pid}::method",
                "cite": cite,
                "paper_id": pid,
                "title": p["title"],
                "title_zh": p.get("title_zh", ""),
                "section": "核心方法",
                "category": "method",
                "text": f"{p.get('method', '')} Modules: {mods}.",
            }
        )
        # 4. Datasets & Quantitative Metrics chunk
        chunks.append(
            {
                "chunk_id": f"{pid}::metrics",
                "cite": cite,
                "paper_id": pid,
                "title": p["title"],
                "title_zh": p.get("title_zh", ""),
                "section": "实验指标",
                "category": "experiments",
                "text": f"Datasets: {p.get('datasets', '')}. Results: {p.get('metrics', '')}",
            }
        )
        # 5. Limitations & Open Bottlenecks chunk
        chunks.append(
            {
                "chunk_id": f"{pid}::limitations",
                "cite": cite,
                "paper_id": pid,
                "title": p["title"],
                "title_zh": p.get("title_zh", ""),
                "section": "局限与不足",
                "category": "limitations",
                "text": "；".join(p.get("limitations") or []),
            }
        )

    # Add pure-English curated research passages from demo_corpus.json (simulating newly uploaded untranslated English PDFs!)
    demo_path = data_dir / "demo_corpus.json"
    seen_sents = set()
    if demo_path.is_file():
        demo_rows = json.loads(demo_path.read_text(encoding="utf-8"))
        for row in demo_rows:
            if str(row.get("id", "")).startswith("author-"):
                continue
            s = re.sub(r"^Sentence:\s*", "", row.get("input", ""))
            s = re.sub(r"\[\[\s*(.*?)\s*\]\]", r"\1", s)
            s = re.sub(r"<<\s*(.*?)\s*>>", r"\1", s)
            s = re.sub(r"\s+", " ", s).strip()
            seen_sents.add(s)
            chunks.append(
                {
                    "chunk_id": f"en::{row['id']}",
                    "cite": 50 + len(seen_sents),
                    "paper_id": row["id"],
                    "title": f"Untranslated English Paper ({row.get('topic', 'AI')})",
                    "title_zh": "",
                    "section": "English Passage",
                    "category": "en_passage",
                    "text": s,
                }
            )

    # Add 200 real unmarked English scientific sentences from ACL SciERC as domain distractors
    scierc_path = data_dir / "scierc_test.json"
    if scierc_path.is_file():
        scierc_rows = json.loads(scierc_path.read_text(encoding="utf-8"))
        dist_count = 0
        for row in scierc_rows:
            s = re.sub(r"^Sentence:\s*", "", row.get("input", ""))
            s = re.sub(r"\[\[\s*(.*?)\s*\]\]", r"\1", s)
            s = re.sub(r"<<\s*(.*?)\s*>>", r"\1", s)
            s = re.sub(r"\s+", " ", s).strip()
            if len(s) >= 45 and s not in seen_sents:
                seen_sents.add(s)
                dist_count += 1
                chunks.append(
                    {
                        "chunk_id": f"scierc-distractor-{dist_count:03d}",
                        "cite": 100 + dist_count,
                        "paper_id": f"scierc-{dist_count:03d}",
                        "title": "ACL SciERC Scientific Literature Passage",
                        "title_zh": "",
                        "section": "Scientific Passage",
                        "category": "distractor",
                        "text": s,
                    }
                )
                if dist_count >= max_distractors:
                    break

    return chunks


def evaluate_mode(
    engine: HybridRetrievalEngine,
    chunks: List[Dict[str, Any]],
    queries: List[Dict[str, Any]],
    mode: str,
    require_local_neural: bool = False,
) -> Dict[str, Any]:
    r1_hits = 0
    r3_hits = 0
    r5_hits = 0
    paper_r1_hits = 0
    mrr5_sum = 0.0
    ndcg5_sum = 0.0
    total_ms = 0.0
    cat_stats: Dict[str, Dict[str, float]] = {}
    rankings = []

    if not queries:
        raise ValueError("The benchmark contains no queries")
    paper_by_chunk = {c["chunk_id"]: c["paper_id"] for c in chunks}
    if len(paper_by_chunk) != len(chunks):
        raise ValueError("Corpus chunk IDs must be unique")
    paper_sizes = Counter(paper_by_chunk.values())
    missing = {q["gold_chunk_id"] for q in queries} - paper_by_chunk.keys()
    if missing:
        raise ValueError(f"Gold chunks missing from corpus: {sorted(missing)}")

    # Warmup index cache once so per-query latency measures search + fusion + rerank cleanly
    engine.search(queries[0]["query"], chunks, top_k=5, mode=mode)

    backends_info: Dict[str, Any] = {}
    for q in queries:
        gold_cid = q["gold_chunk_id"]
        gold_pid = paper_by_chunk[gold_cid]
        cat = q["category"]
        out = engine.search(q["query"], chunks, top_k=5, mode=mode, diversify_by_cite=False)
        backends_info = out.get("backends", {})
        if require_local_neural and mode != "bm25":
            if not backends_info.get("dense", "").startswith("Neural-BiEncoder"):
                raise RuntimeError(f"{mode}: local neural embedding was not used")
            if mode == "hybrid_rerank" and not backends_info.get("reranker", "").startswith("Neural-CrossEncoder"):
                raise RuntimeError(f"{mode}: local neural reranking was not used")
        total_ms += out["ms"]

        top5 = out["results"]
        top_cids = [r["chunk_id"] for r in top5]
        top_pids = [r["paper_id"] for r in top5]
        rankings.append({"query_id": q.get("id"), "gold_chunk_id": gold_cid, "top5_chunk_ids": top_cids})

        hit1 = 1 if (top_cids and top_cids[0] == gold_cid) else 0
        hit3 = 1 if gold_cid in top_cids[:3] else 0
        hit5 = 1 if gold_cid in top_cids[:5] else 0
        p_hit1 = 1 if (top_pids and top_pids[0] == gold_pid) else 0

        rr = 0.0
        if gold_cid in top_cids:
            rank_1 = top_cids.index(gold_cid) + 1
            rr = 1.0 / rank_1

        # Graded NDCG@5: gain=1.0 for exact target chunk, gain=0.25 for sibling chunk of same paper
        dcg = 0.0
        for rank_idx, r in enumerate(top5, start=1):
            rel = 1.0 if r["chunk_id"] == gold_cid else (0.25 if r["paper_id"] == gold_pid else 0.0)
            if rel > 0:
                dcg += rel / math.log2(rank_idx + 1)
        # Only real sibling passages can contribute partial relevance to the ideal ranking.
        ideal_depth = min(5, paper_sizes[gold_pid])
        idcg = 1.0 + sum(0.25 / math.log2(rank + 1) for rank in range(2, ideal_depth + 1))
        ndcg = dcg / idcg

        r1_hits += hit1
        r3_hits += hit3
        r5_hits += hit5
        paper_r1_hits += p_hit1
        mrr5_sum += rr
        ndcg5_sum += ndcg

        st = cat_stats.setdefault(cat, {"n": 0, "r1": 0.0, "r5": 0.0, "mrr5": 0.0})
        st["n"] += 1
        st["r1"] += hit1
        st["r5"] += hit5
        st["mrr5"] += rr

    n = len(queries)
    per_cat = {
        cat: {
            "count": int(st["n"]),
            "recall_at_1": round(st["r1"] / st["n"] * 100, 2),
            "recall_at_5": round(st["r5"] / st["n"] * 100, 2),
            "mrr_at_5": round(st["mrr5"] / st["n"] * 100, 2),
        }
        for cat, st in cat_stats.items()
    }

    return {
        "mode": mode,
        "num_queries": n,
        "corpus_chunks": len(chunks),
        "paper_hit_at_1": round(paper_r1_hits / n * 100, 2),
        "recall_at_1": round(r1_hits / n * 100, 2),
        "recall_at_3": round(r3_hits / n * 100, 2),
        "recall_at_5": round(r5_hits / n * 100, 2),
        "mrr_at_5": round(mrr5_sum / n * 100, 2),
        "ndcg_at_5": round(ndcg5_sum / n * 100, 2),
        "avg_latency_ms": round(total_ms / n, 2),
        "by_category": per_cat,
        "backends": backends_info,
        "rankings": rankings,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 4-Stage Hybrid RAG Ablation")
    parser.add_argument("--data_dir", default=str(BASE_DIR / "data"))
    parser.add_argument("--out_file", default=str(BASE_DIR / "results" / "rag_ablation_metrics.json"))
    parser.add_argument("--require-local-neural", action="store_true",
                        help="Require local neural embedding and reranking for all applicable queries. "
                             "Defaults to BAAI/bge-m3 and BAAI/bge-reranker-v2-m3. "
                             "SCI_EMBED_MODEL and SCI_RERANK_MODEL can point at local weights.")
    args = parser.parse_args()
    if args.require_local_neural:
        if not HAS_SENTENCE_TRANSFORMERS:
            parser.error("Local neural evaluation requires sentence-transformers")
        os.environ["SCI_USE_NEURAL_EMBED"] = "1"
        os.environ["SCI_USE_NEURAL_RERANK"] = "1"
        for api in ("SCI_EMBED_API_URL", "SCI_RERANK_API_URL"):
            os.environ.pop(api, None)

    data_dir = Path(args.data_dir)
    query_bytes = (data_dir / "rag_eval_benchmark.json").read_bytes()
    queries = json.loads(query_bytes)
    chunks = build_eval_corpus(data_dir)
    engine = HybridRetrievalEngine()

    modes = [
        ("bm25", "1. Sparse Only (Okapi BM25)"),
        ("dense", "2. Dense Vector Only"),
        ("hybrid_rrf", "3. Hybrid BM25 + Dense (RRF k=60)"),
        ("hybrid_rerank", "4. Hybrid RRF + Stage-3 Reranker"),
    ]

    summary_rows = []
    print(f"\n====== SciGraph v4.0 Retrieval Ablation ({len(queries)} Queries / {len(chunks)} Scientific Chunks) ======")
    print(f"{'Configuration':<36} | {'R@1':>6} | {'R@3':>6} | {'R@5':>6} | {'MRR@5':>6} | {'Paper@1':>7} | {'Latency':>8}")
    print("-" * 92)
    for m_code, m_label in modes:
        res = evaluate_mode(engine, chunks, queries, m_code, require_local_neural=args.require_local_neural)
        res["label"] = m_label
        summary_rows.append(res)
        print(
            f"{m_label:<36} | {res['recall_at_1']:5.2f}% | {res['recall_at_3']:5.2f}% | "
            f"{res['recall_at_5']:5.2f}% | {res['mrr_at_5']:5.2f}% | {res['paper_hit_at_1']:6.2f}% | "
            f"{res['avg_latency_ms']:5.2f} ms"
        )

    print("\n--- Per-Category Recall@1 Breakdown ---")
    cats = ["cross_lingual", "synonym_paraphrase", "exact_acronym_metric", "section_disambiguation"]
    print(f"{'Mode':<16} | " + " | ".join(f"{c:<22}" for c in cats))
    print("-" * 116)
    for row in summary_rows:
        bc = row["by_category"]
        vals = " | ".join(f"R@1={bc[c]['recall_at_1']:5.1f}% (R@5={bc[c]['recall_at_5']:5.1f}%)" for c in cats)
        print(f"{row['mode']:<16} | {vals}")

    out_path = Path(args.out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    corpus_bytes = json.dumps(chunks, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    packages = {}
    for name in ("numpy", "scipy", "scikit-learn", "sentence-transformers", "torch"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            pass
    report = {
        "scoring_version": 2,
        "query_sha256": hashlib.sha256(query_bytes).hexdigest(),
        "corpus_sha256": hashlib.sha256(corpus_bytes).hexdigest(),
        "runtime": {"python": platform.python_version(), "os": platform.system(), "arch": platform.machine(),
                    "packages": packages},
        "ablation": summary_rows,
    }
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved full ablation report to: {out_path}")


if __name__ == "__main__":
    main()
