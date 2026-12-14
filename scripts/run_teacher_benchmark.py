"""Run the existing SciGraph AgentBench grader with isolated workers and a per-task checkpoint."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def atomic_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def run_case(task, env_file):
    # Read the project settings in this worker. No user library, tokens or session IDs are checkpointed.
    from sci_agent import ENGINE_CONFIG, EngineConfig, _load_dotenv
    from eval_agent_bench import evaluate_agent_benchmark
    if env_file:
        _load_dotenv(env_file)
    cfg = EngineConfig()
    if cfg.resolve_active_mode() != "api" or not cfg.api_url.startswith("https://"):
        raise ValueError("Expected a configured HTTPS Teacher endpoint")
    ENGINE_CONFIG.update(mode="api", api_url=cfg.api_url, api_key=cfg.api_key, model_name=cfg.model_name)
    result = evaluate_agent_benchmark([task], require_live=True)
    return result["records"][0]


def aggregate(tasks, records, model):
    records = [records[t["id"]] for t in tasks if t["id"] in records]
    if not records:
        return {"summary": {"model": model, "num_tasks": 0, "complete": False}, "records": []}
    turns = [r for row in records for r in row["turn_results"]]
    def pct(records, field):
        return round(100 * sum(r[field] for r in records) / len(records), 2) if records else None
    def mean(field):
        return round(sum(r[field] for r in records) / len(records), 2)
    categories = {}
    for cat in dict.fromkeys(r["category"] for r in records):
        batch = [r for r in records if r["category"] == cat]
        categories[cat] = {"count": len(batch), "tool_f1_pct": pct(batch, "tool_f1_fraction"),
                           "success_rate_pct": pct(batch, "task_success")}
    summary = {"model": model, "complete": len(records) == len(tasks), "num_tasks": len(records),
               "num_turns": len(turns), "protocols_per_turn": dict(Counter(t["protocol"] for t in turns)),
               "turns_with_answers": sum(t["ok"] for t in turns),
               "tool_precision_pct": pct(records, "tool_precision"), "tool_recall_pct": pct(records, "tool_recall"),
               "tool_f1_pct": pct(records, "tool_f1_fraction"), "task_success_rate_pct": pct(records, "task_success"),
               "paper_coref_acc_pct": pct([r for r in records if r["paper_scored"]], "paper_resolution_ok"),
               "citation_validity_pct": pct(records, "citation_ok"), "claim_faithfulness_pct": mean("claim_faithfulness_pct"),
               "numeric_grounding_pct": mean("numeric_grounding_pct"),
               "trap_abstention_acc_pct": pct([r for r in records if r["trap_interception_ok"] is not None],
                                              "trap_interception_ok"),
               "avg_turn_latency_ms": round(sum(t["ms"] for t in turns) / len(turns), 1), "by_category": categories}
    return {"summary": summary, "records": records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, default=ROOT / ".env")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "agent_bench_deepseek_verified.json")
    parser.add_argument("--bench", type=Path, default=ROOT / "data" / "agent_eval_benchmark.json")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if not 1 <= args.workers <= 4:
        parser.error("workers must be 1..4")
    for var in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[var] = "1"
    os.environ["SCIGRAPH_EPHEMERAL_LIBRARY"] = "1"
    from sci_agent import EngineConfig, _load_dotenv
    _load_dotenv(args.env_file)
    cfg = EngineConfig()
    if cfg.resolve_active_mode() != "api":
        parser.error("No Teacher API configured")
    task_bytes = args.bench.read_bytes()
    tasks = json.loads(task_bytes)
    files = ["research_agent.py", "eval_agent_bench.py", "hybrid_retriever.py", "sci_agent.py", "paper_engine.py"]
    digest = hashlib.sha256(task_bytes + cfg.model_name.encode() + cfg.api_url.encode() +
                           b"".join((ROOT / "scripts" / f).read_bytes() for f in files) +
                           (ROOT / "data" / "starter_packs.json").read_bytes()).hexdigest()[:16]
    out = args.out
    journal = out.parent / (out.stem + "_cases") / digest
    journal.mkdir(parents=True, exist_ok=True)
    records = {}
    if out.is_file():
        prior = json.loads(out.read_text(encoding="utf-8"))
        if prior.get("checkpoint_id") == digest:
            records = {r["id"]: r for r in prior["records"]}
    for task in tasks:
        cache = journal / (task["id"] + ".json")
        if cache.is_file():
            records[task["id"]] = json.loads(cache.read_text(encoding="utf-8"))
    print(f"{cfg.model_name} | {len(records)}/{len(tasks)} checkpointed | workers {args.workers}", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_case, t, args.env_file):t["id"] for t in tasks if t["id"] not in records}
        for future in as_completed(futures):
            id_ = futures[future]
            try:
                record = future.result()
            except Exception as exc:
                status = getattr(getattr(exc, "response", None), "status_code", None)
                print(f"{id_}: {type(exc).__name__}, HTTP {status}; no offline result accepted", flush=True)
                continue
            records[id_] = record
            atomic_json(journal / (id_ + ".json"), record)
            progress = aggregate(tasks, records, cfg.model_name)
            progress["checkpoint_id"] = digest
            atomic_json(out, progress)
            print(f"{len(records):02d}/{len(tasks)} {id_} {'pass' if record['task_success'] else 'fail'}", flush=True)
    report = aggregate(tasks, records, cfg.model_name)
    report["checkpoint_id"] = digest
    atomic_json(out, report)
    if not report["summary"]["complete"]:
        raise SystemExit("Incomplete: rerun to resume outstanding transport failures")
    print(json.dumps(report["summary"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

