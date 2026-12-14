"""Replay the original 32 tasks against an explicitly named local OpenAI-compatible model."""
import argparse
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

import requests

from multitask_protocol import ROOT, load_json, save_json, signature


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", required=True, type=Path, help="Completed local HF arm report")
    p.add_argument("--url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--data", type=Path, default=ROOT/"data/agent_eval_benchmark.json")
    p.add_argument("--show-name", action="store_true", help="Print the required served model name and exit")
    args = p.parse_args()
    arm = load_json(args.report)["run"]
    model = f"scigraph-{arm['arm']}-{(arm['adapter'] or arm['weights'])[:12]}"
    if args.show_name:
        print(model)
        return
    endpoint = args.url.rstrip("/")
    if urlsplit(endpoint).hostname not in ("localhost","127.0.0.1","::1"):
        p.error("Use the local inference process or a loopback SSH tunnel")
    resp = requests.get(endpoint+"/models", timeout=10)
    resp.raise_for_status()
    if model not in {r["id"] for r in resp.json()["data"]}:
        p.error("The endpoint is not serving "+model)
    os.environ["SCIGRAPH_EPHEMERAL_LIBRARY"]="1"
    os.environ["SCI_MODE"]="vllm"
    from sci_agent import ENGINE_CONFIG
    from eval_agent_bench import evaluate_agent_benchmark
    from run_teacher_benchmark import aggregate
    ok, reason = ENGINE_CONFIG.update(mode="vllm", api_url=endpoint+"/chat/completions", api_key="EMPTY", model_name=model)
    if not ok:
        raise ValueError(reason)
    tasks = load_json(args.data)
    src = Path(__file__).parent
    code = [ (src/n).read_text(encoding="utf-8") for n in
             ("eval_agent_bench.py","research_agent.py","sci_agent.py","paper_engine.py","hybrid_retriever.py") ]
    run_id = signature([model, tasks, code, load_json(args.data.parent/"starter_packs.json")])
    output = args.report.parent/"agentbench.json"
    prior = load_json(output) if output.exists() else {"records":[], "checkpoint":run_id}
    if prior["checkpoint"] != run_id:
        raise ValueError("Checkpoint model, grader or benchmark differs")
    records = {r["id"]:r for r in prior["records"]}
    for task in tasks:
        if task["id"] in records:
            continue
        row = evaluate_agent_benchmark([task], require_live=True)["records"][0]
        if any(t["protocol"] == "offline_planner" for t in row["turn_results"]):
            raise RuntimeError("Offline result received for " + task["id"])
        records[task["id"]] = row
        save_json(output, {**aggregate(tasks,records,model), "checkpoint":run_id})
        print(f"{len(records)}/{len(tasks)} {task['id']}",flush=True)


if __name__ == "__main__":
    main()
