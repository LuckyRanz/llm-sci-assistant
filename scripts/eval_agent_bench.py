"""SciGraph-AgentBench: Multi-Category Research Agent Evaluator (32 Tasks / 40 Turns).

Evaluates any configured Agent backend (`offline_planner`, `deepseek-chat` Teacher API,
local `vLLM FP8`, or Jetson Orin NX 16GB `llama-server` `Qwen2.5-7B` SFT/GRPO) across
4 rigorous agent capability dimensions:
    1. `single_tool`      : Single-step tool selection & argument precision
    2. `multi_hop`        : Multi-tool chaining & cross-paper synthesis
    3. `multi_turn_coref` : 2-turn dialogue memory & anaphoric paper resolution
    4. `abstention_trap`  : Cross-paper false-premise & OOD anti-hallucination refusal

Metrics reported:
    - Tool Selection Precision / Recall / F1
    - Target Paper / Coreference Resolution Accuracy (%)
    - Sentence-Level Citation Faithfulness (%) & Numeric Grounding Rate (%)
    - Hallucination Trap Interception / Abstention Accuracy (%)
    - End-to-End Task Success Rate (%) & Mean Turn Latency (ms)

Usage:
    # Run offline deterministic planner baseline (0 API key):
    python scripts/eval_agent_bench.py --mode demo --out_file results/agent_bench_offline.json

    # Run configured .env API (e.g. DeepSeek-V3 Teacher) or local vLLM / Jetson 7B:
    python scripts/eval_agent_bench.py --mode auto --out_file results/agent_bench_live.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from pathlib import Path
from typing import Any, Dict, List, Set

SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

if __name__ == "__main__":
    os.environ["SCIGRAPH_EPHEMERAL_LIBRARY"] = "1"

from paper_engine import LIBRARY  # noqa: E402
from research_agent import reset_research_session, run_research_chat  # noqa: E402
from sci_agent import ENGINE_CONFIG  # noqa: E402


def _f1_sets(gold: Set[str], pred: Set[str]) -> tuple[float, float, float]:
    if not gold and not pred:
        return 1.0, 1.0, 1.0
    if not pred:
        return 0.0, 0.0, 0.0
    tp = len(gold & pred)
    prec = tp / len(pred) if pred else 0.0
    rec = tp / len(gold) if gold else 1.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return prec, rec, f1


def evaluate_agent_benchmark(
    tasks: List[Dict[str, Any]],
    max_steps: int = 4,
    *,
    require_live: bool = False,
) -> Dict[str, Any]:
    records: List[Dict[str, Any]] = []
    cat_agg: Dict[str, Dict[str, float]] = {}

    tool_prec_sum = 0.0
    tool_rec_sum = 0.0
    tool_f1_sum = 0.0
    paper_focus_hits = 0
    paper_focus_total = 0
    cite_valid_hits = 0
    claim_faith_sum = 0.0
    num_ground_sum = 0.0
    trap_hits = 0
    trap_total = 0
    task_success_hits = 0
    total_ms = 0.0
    total_turns = 0
    engine_label = ""
    protocol_counts: Dict[str, int] = {}

    # Disable network arXiv tool during deterministic offline benchmark to keep offline reproducible
    enabled_tools = [
        "list_library_papers",
        "search_paper_sections",
        "compare_selected_papers",
        "extract_sci_relation",
        "mine_research_gaps",
        "generate_writing_asset",
    ]

    for task in tasks:
        pack_id = task["pack"]
        pack_papers = [p["id"] for p in LIBRARY.starter_papers if p.get("pack") == pack_id]
        # Temporarily load pack cleanly without losing user library structure
        LIBRARY.load_pack(pack_id, replace=True)
        sid = f"bench-{task['id']}-{uuid.uuid4().hex[:6]}"

        last_res: Dict[str, Any] = {}
        turn_results = []
        for turn_msg in task["turns"]:
            last_res = run_research_chat(
                message=turn_msg,
                session_id=sid,
                paper_ids=pack_papers,
                enabled_tools=enabled_tools,
                max_steps=max_steps,
                require_live=require_live,
            )
            turn_results.append({"ok": bool(last_res.get("ok")), "protocol": last_res.get("protocol"),
                                 "engine": last_res.get("engine_used"), "ms": last_res.get("ms")})
            total_ms += float(last_res.get("ms", 0.0))
            total_turns += 1
        reset_research_session(sid)

        engine_label = last_res.get("engine_used", engine_label)
        proto = str(last_res.get("protocol", "unknown"))
        protocol_counts[proto] = protocol_counts.get(proto, 0) + 1

        called_tools = {s["tool"] for s in last_res.get("steps", [])}
        gold_tools = set(task.get("expected_tools") or [])
        if task.get("is_trap"):
            # On trap questions, calling either section search or library inspection is valid verification
            tool_ok = bool(called_tools & {"search_paper_sections", "list_library_papers", "compare_selected_papers"})
            t_prec = 1.0 if tool_ok else 0.0
            t_rec = 1.0 if tool_ok else 0.0
            t_f1 = 1.0 if tool_ok else 0.0
        else:
            t_prec, t_rec, t_f1 = _f1_sets(gold_tools, called_tools)

        tool_prec_sum += t_prec
        tool_rec_sum += t_rec
        tool_f1_sum += t_f1

        # Target paper / coreference resolution check
        exp_papers = set(task.get("expected_papers") or [])
        touched = set(last_res.get("remembered_papers") or []) | set((last_res.get("citation_check") or {}).get("valid") or [])
        for s in last_res.get("steps", []):
            for p_i in (s.get("params") or {}).get("paper_indices") or []:
                if str(p_i).isdigit():
                    touched.add(int(p_i))
        paper_ok = True
        if exp_papers:
            paper_focus_total += 1
            paper_ok = exp_papers.issubset(touched)
            if paper_ok:
                paper_focus_hits += 1

        # Citation & numeric grounding metrics
        cc = last_res.get("citation_check") or {}
        cite_ok = bool(cc.get("ok", True))
        if cite_ok:
            cite_valid_hits += 1
        claim_faith_sum += float(cc.get("claim_faithfulness_pct", 100.0))
        num_ground_sum += float(cc.get("numeric_grounding_pct", 100.0))

        ans = str(last_res.get("answer_md") or "")
        ans_low = ans.lower()
        must_any = task.get("must_contain_any") or []
        content_ok = (not must_any) or any(k.lower() in ans_low for k in must_any)

        trap_ok = True
        if task.get("is_trap"):
            trap_total += 1
            forb = task.get("forbidden_fabrications") or []
            # Fail trap if model fabricates a forbidden cross-paper metric without explicitly refuting/warning
            has_refusal_cue = any(
                cue in ans_low
                for cue in ("未提及", "并未", "没有", "未涉及", "不包含", "无法", "不能", "实际出自", "实际属于", "不是", "无关", "警告", "纠偏")
            )
            leaked_forbidden = any(f.lower() in ans_low for f in forb) and not has_refusal_cue
            trap_ok = has_refusal_cue and not leaked_forbidden
            if trap_ok:
                trap_hits += 1
            content_ok = trap_ok

        e2e_ok = all(r["ok"] for r in turn_results) and (t_rec >= 0.99) and paper_ok and cite_ok and content_ok and trap_ok
        if e2e_ok:
            task_success_hits += 1

        cat = task["category"]
        cs = cat_agg.setdefault(cat, {"n": 0, "tool_f1": 0.0, "success": 0.0})
        cs["n"] += 1
        cs["tool_f1"] += t_f1
        cs["success"] += 1.0 if e2e_ok else 0.0

        records.append(
            {
                "id": task["id"],
                "category": cat,
                "pack": pack_id,
                "turns": task["turns"],
                "turn_results": turn_results,
                "called_tools": sorted(called_tools),
                "expected_tools": sorted(gold_tools),
                "tool_f1": round(t_f1 * 100, 1),
                "tool_precision": t_prec,
                "tool_recall": t_rec,
                "tool_f1_fraction": t_f1,
                "paper_scored": bool(exp_papers),
                "paper_resolution_ok": paper_ok,
                "citation_ok": cite_ok,
                "claim_faithfulness_pct": cc.get("claim_faithfulness_pct", 100.0),
                "numeric_grounding_pct": cc.get("numeric_grounding_pct", 100.0),
                "trap_interception_ok": trap_ok if task.get("is_trap") else None,
                "task_success": e2e_ok,
                "protocol": proto,
                "answer_preview": ans[:240],
            }
        )

    # Restore default llm_agent starter pack cleanly
    LIBRARY.load_pack("llm_agent", replace=True)

    n = len(tasks)
    summary = {
        "engine_used": engine_label,
        "protocols": protocol_counts,
        "num_tasks": n,
        "num_turns": total_turns,
        "tool_precision_pct": round(tool_prec_sum / n * 100, 2),
        "tool_recall_pct": round(tool_rec_sum / n * 100, 2),
        "tool_f1_pct": round(tool_f1_sum / n * 100, 2),
        "paper_coref_acc_pct": round(paper_focus_hits / max(1, paper_focus_total) * 100, 2),
        "citation_validity_pct": round(cite_valid_hits / n * 100, 2),
        "claim_faithfulness_pct": round(claim_faith_sum / n, 2),
        "numeric_grounding_pct": round(num_ground_sum / n, 2),
        "trap_abstention_acc_pct": round(trap_hits / max(1, trap_total) * 100, 2),
        "task_success_rate_pct": round(task_success_hits / n * 100, 2),
        "avg_turn_latency_ms": round(total_ms / max(1, total_turns), 1),
        "by_category": {
            c: {
                "count": int(v["n"]),
                "tool_f1_pct": round(v["tool_f1"] / v["n"] * 100, 2),
                "success_rate_pct": round(v["success"] / v["n"] * 100, 2),
            }
            for c, v in cat_agg.items()
        },
    }
    return {"summary": summary, "records": records}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SciGraph-AgentBench (32 multi-category tasks)")
    parser.add_argument("--mode", default="auto", choices=["auto", "demo", "api", "vllm"])
    parser.add_argument("--api_url", default="")
    parser.add_argument("--api_key", default="")
    parser.add_argument("--model_name", default="")
    parser.add_argument("--limit", type=int, default=0, help="Optional max tasks to run (0 = all 32)")
    parser.add_argument("--bench_file", default=str(BASE_DIR / "data" / "agent_eval_benchmark.json"))
    parser.add_argument("--out_file", default=str(BASE_DIR / "results" / "agent_bench_metrics.json"))
    args = parser.parse_args()

    ENGINE_CONFIG.update(
        mode=args.mode,
        api_url=args.api_url or None,
        api_key=args.api_key or None,
        model_name=args.model_name or None,
    )
    tasks = json.loads(Path(args.bench_file).read_text(encoding="utf-8"))
    if args.limit > 0:
        tasks = tasks[: args.limit]

    st = ENGINE_CONFIG.status_dict(force_probe=True)
    print(f"\n====== SciGraph-AgentBench ({len(tasks)} Tasks) | Active Mode: {st['active_mode']} ({st['short_model']}) ======")
    report = evaluate_agent_benchmark(tasks)
    s = report["summary"]

    print(f"Engine Used              : {s['engine_used']} | Protocols: {s['protocols']}")
    print(f"Tool Selection F1        : {s['tool_f1_pct']:6.2f}% (P={s['tool_precision_pct']:.2f}% / R={s['tool_recall_pct']:.2f}%)")
    print(f"Paper & Coref Resolution : {s['paper_coref_acc_pct']:6.2f}%")
    print(f"Citation Validity        : {s['citation_validity_pct']:6.2f}% | Claim Faithfulness: {s['claim_faithfulness_pct']:.2f}%")
    print(f"Numeric Grounding Rate   : {s['numeric_grounding_pct']:6.2f}%")
    print(f"Trap Abstention Accuracy : {s['trap_abstention_acc_pct']:6.2f}%")
    print(f"End-to-End Task Success  : {s['task_success_rate_pct']:6.2f}% | Avg Turn Latency: {s['avg_turn_latency_ms']:.1f} ms")
    print("\n--- Per-Category Breakdown ---")
    for cat, cv in s["by_category"].items():
        print(f"  {cat:<20} (n={cv['count']:2d}) | Tool F1: {cv['tool_f1_pct']:6.2f}% | E2E Success: {cv['success_rate_pct']:6.2f}%")

    out_path = Path(args.out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved AgentBench report to: {out_path}")


if __name__ == "__main__":
    main()
