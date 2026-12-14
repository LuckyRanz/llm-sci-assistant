"""Verify the Stage 4 experiment and export its JSON records.

Run next to the original scripts on AutoDL:
    python scripts/verify_stage4_results.py export --base /path/to/Qwen2.5-7B-Instruct --out stage4-results.zip
Review in the original checkout on a CPU:
    python scripts/verify_stage4_results.py verify stage4-results.zip

Offline scores use the full generated text. AgentBench stores the called-tool sets, turn metadata,
grader decisions and an answer preview. This tool rechecks tool scores, coverage and aggregation.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from eval_multitask_7b import ARMS, aggregate
from multitask_protocol import ROOT, eval_cases, load_json, signature
from multitask_scoring import score_case
from run_teacher_benchmark import aggregate as aggregate_agentbench

PHASES = ("sft", "merge", "dpo", "grpo")
EVALUATOR_FILES = ("eval_multitask_7b.py", "multitask_scoring.py", "multitask_protocol.py", "benchmarks.py")
TRAINER_FILES = ("multitask_protocol.py", "multitask_scoring.py", "train_grpo_7b.py", "prepare_stage4.py", "run_stage4.py")
AGENT_FILES = ("eval_agent_bench.py", "research_agent.py", "sci_agent.py", "paper_engine.py", "hybrid_retriever.py")
REQUIRED = ("experiment.json", "token_lengths.json", *(f"{p}.complete.json" for p in PHASES),
            *(f"{p}/train_results.json" for p in ("sft", "dpo", "grpo")),
            "sft/trainer_state.json", "dpo/trainer_state.json", "grpo/stage4_run.json", "grpo/stage4_complete.json",
            "eval/comparison.json", "eval/agentbench_comparison.json",
            *(f"eval/{arm}/{file}.json" for arm in ARMS for file in ("report", "agentbench")))
TRAINING_RECORDS = ("sft/eval_results.json", "dpo_execution.json")
QWEN_REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"
QWEN_SHARDS = dict(zip(
    (f"model-{i:05d}-of-00004.safetensors" for i in range(1, 5)),
    ("a1333e6293854747c481288ea83b348226af178dd565c49b6f9495ba1966aba7",
     "f5d25a2772cb825164a2a2c0fb6d51a87e282abf21e4dd75bc5cfb3cd0ea6185",
     "8efdec4c1bc12317ae1a38dc42b595ce777738a64deea3fcb8a0a91381bcdfd5",
     "1a72d403cdf0c1ec3cb7f289f17b394a01e64394c2e9b3c0f94dbce3faf879bd")
))


def check(condition, label):
    if not condition:
        raise ValueError(label)


def close_values(actual, expected):
    # Python 3.12 changed float summation. Tolerate rounding across the training and review hosts.
    if isinstance(expected, dict):
        return isinstance(actual, dict) and actual.keys() == expected.keys() and all(
            close_values(actual[key], value) for key, value in expected.items())
    if type(expected) is float:
        return type(actual) in (int, float) and math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-10)
    return actual == expected


def source_texts(files):
    return [(ROOT / "scripts" / name).read_text(encoding="utf-8") for name in files]


def rows_by_id(rows, expected, label):
    indexed = {row["id"]: row for row in rows}
    check(len(indexed) == len(rows) and indexed.keys() == set(expected), f"{label}: missing, duplicate or foreign IDs")
    return indexed


def verify_predictions(report, cases):
    arm = report["run"]["arm"]
    rows = rows_by_id(report["records"], (c["id"] for c in cases), arm)
    scored = []
    for case in cases:
        item = rows[case["id"]]
        check(case["task"] == item["task"] and isinstance(item["raw"], str), f"{arm}: malformed {case['id']}")
        metrics = score_case(case, item["raw"])
        check(close_values(item["metrics"], metrics), f"{arm}: per-case score differs for {case['id']}")
        scored.append((case, item["raw"], metrics))
    check(close_values(report["summary"], aggregate(scored)), f"{arm}: offline summary differs")


def verify_agentbench(report, tasks, model, code, packs):
    rows = rows_by_id(report["records"], (t["id"] for t in tasks), model)
    for task in tasks:
        row = rows[task["id"]]
        check(all(row[k] == task[k] for k in ("turns", "pack", "category")) and
              row["expected_tools"] == sorted(set(task.get("expected_tools") or [])), f"{model}: task changed")
        turns = row["turn_results"]
        check(len(turns) == len(task["turns"]) and all(
            t["protocol"] in {"native_function_calling", "chatml_tool_call", "json_react_fallback", "direct_chat"}
            for t in turns), f"{model}: incomplete turn or offline planner")
        check(row["protocol"] == turns[-1]["protocol"] and all(type(t["ok"]) is bool and t["ms"] >= 0 for t in turns),
              f"{model}: invalid turn metadata")
        called = set(row["called_tools"])
        expected = set(row["expected_tools"])
        if task.get("is_trap"):
            precision = recall = tool_f1 = float(bool(called & {"search_paper_sections", "list_library_papers", "compare_selected_papers"}))
        else:
            hits = len(called & expected)
            precision = hits / len(called) if called else float(not expected)
            recall = hits / len(expected) if expected else 1.0
            tool_f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        for key, value in (("tool_precision", precision), ("tool_recall", recall), ("tool_f1_fraction", tool_f1)):
            check(close_values(row[key], value), f"{model}: {task['id']} {key} differs")
        check(row["paper_scored"] == bool(task.get("expected_papers")), f"{model}: paper criterion differs")
        if row["task_success"]:
            check(all(t["ok"] for t in turns) and recall >= 0.99 and row["paper_resolution_ok"] and row["citation_ok"]
                  and (not task.get("is_trap") or row["trap_interception_ok"]), f"{model}: unsupported success for {task['id']}")
    check(report["checkpoint"] == signature([model, tasks, code, packs]), f"{model}: wrong grader or snapshot")
    summary = aggregate_agentbench(tasks, rows, model)["summary"]
    check(close_values(report["summary"], summary), f"{model}: AgentBench summary differs")
    return summary


def measure_base(folder):
    check({p.name for p in folder.glob("model*.safetensors")} == QWEN_SHARDS.keys(), "Unexpected Qwen shard set")
    combined = hashlib.sha256()
    hashes = {}
    for name in (*QWEN_SHARDS, "config.json"):
        single = hashlib.sha256()
        combined.update(name.encode())
        with (folder / name).open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 << 20), b""):
                single.update(chunk)
                combined.update(chunk)
        hashes[name] = single.hexdigest()
    for name, expected in QWEN_SHARDS.items():
        check(hashes[name] == expected, f"Qwen shard differs from {QWEN_REVISION}: {name}")
    return {"repo": "Qwen/Qwen2.5-7B-Instruct", "revision": QWEN_REVISION,
            "files": hashes, "base_sha256": combined.hexdigest()}


def verify_run(read, base_receipt):
    data = ROOT / "data"
    manifest = load_json(data / "stage4/manifest.json")
    run = read("experiment.json")
    check(run["manifest"] == manifest and run["training_code"] == signature(source_texts(TRAINER_FILES)),
          "Training code or data differs from the original run specification")
    check(run["training_views"] == {s: signature(load_json(data / f"stage4/sft_{s}.json")) for s in ("train", "val")},
          "Prepared SFT examples differ")
    configs = {p: signature((ROOT / f"configs/stage4_{p}.yaml").read_text(encoding="utf-8"))
               for p in ("sft", "merge", "dpo")}
    check(run["factory_configs"] == configs, "SFT, merge or DPO settings differ")
    lengths = read("token_lengths.json")
    check(lengths == load_json(ROOT / "results/stage4_token_lengths.json"), "Qwen token length audit differs")
    check(base_receipt["repo"] == "Qwen/Qwen2.5-7B-Instruct" and base_receipt["revision"] == QWEN_REVISION and
          set(base_receipt["files"]) == set(QWEN_SHARDS) | {"config.json"} and
          re.fullmatch("[0-9a-f]{64}", base_receipt["files"]["config.json"]) and
          all(base_receipt["files"].get(f) == d for f, d in QWEN_SHARDS.items()) and
          run["base_sha256"] == base_receipt["base_sha256"], "Model receipt is not bound to the verified Qwen weights")
    stamps = {p: read(f"{p}.complete.json") for p in PHASES}
    for phase, stamp in stamps.items():
        check(stamp["phase"] == phase and re.fullmatch("[0-9a-f]{64}", stamp["weights"]), f"Invalid {phase} receipt")
        if phase in ("dpo", "grpo"):
            check(stamp["parent"] == stamps["merge"]["weights"], f"Wrong {phase} parent")
        else:
            check(stamp["base"] == run["base_sha256"], f"Wrong {phase} base")
    check(stamps["dpo"]["weights"] != stamps["grpo"]["weights"], "Both preference branches reference the same adapter")
    for arm, epochs in (("sft", 2), ("dpo", 1)):
        state = read(f"{arm}/trainer_state.json")
        check(0 < state["global_step"] == state["max_steps"] and
              abs(state["epoch"] - epochs) <= epochs / state["max_steps"] + 1e-6,
              f"{arm}: expected training epochs were not completed")
    grpo = read("grpo/stage4_complete.json")
    check(grpo["cpu_smoke"] is False and grpo["max_steps"] == -1 and grpo["samples"] == manifest["preference_pairs"]
          and grpo["parent_sha256"] == stamps["merge"]["weights"]
          and grpo["backend"] == run["grpo_backend"] and grpo["backend"] in ("unsloth", "transformers"),
          "GRPO record does not cover the full preference experiment")
    # The single-GPU protocol samples one prompt's group per optimizer step for one epoch.
    check(grpo["global_step"] == grpo["samples"], "GRPO optimizer steps do not cover all training prompts")
    check({k: v for k, v in grpo.items() if k != "global_step"} == read("grpo/stage4_run.json"), "GRPO start and finish records differ")
    for phase in ("sft", "dpo", "grpo"):
        metrics = read(f"{phase}/train_results.json")
        check(metrics["train_runtime"] > 0 and math.isfinite(metrics["train_loss"]), f"{phase}: incomplete trainer metrics")

    cases = eval_cases(data)
    case_hash = signature(cases)
    check(case_hash == manifest["heldout_sha256"] and len(cases) == manifest["heldout_total"], "Held-out split differs")
    tasks = load_json(data / "agent_eval_benchmark.json")
    packs = load_json(data / "starter_packs.json")
    scorer = signature(source_texts(EVALUATOR_FILES))
    agent_code = source_texts(AGENT_FILES)
    comparisons = read("eval/comparison.json")
    live_comparisons = read("eval/agentbench_comparison.json")
    check(set(comparisons) == set(live_comparisons) == set(ARMS), "Comparison is missing an arm")
    common = None
    for arm in ARMS:
        report = read(f"eval/{arm}/report.json")
        meta = report["run"]
        weights = run["base_sha256"] if arm == "base" else stamps["merge"]["weights"]
        adapter = stamps[arm]["weights"] if arm in ("grpo", "dpo") else None
        check((meta["arm"], meta["weights"], meta["adapter"]) == (arm, weights, adapter), f"{arm}: wrong model")
        check(meta["subset"] is None and meta["device_type"] == "cuda" and meta["count"] == len(cases)
              and meta["cases"] == case_hash and meta["scorer"] == scorer, f"{arm}: wrong model evaluation protocol")
        check(meta["decoding"] == "greedy" and meta["batch_size"] > 0 and meta["dtype"] in ("torch.float16", "torch.bfloat16")
              and lengths["eval_reference_completion"] <= meta["max_new"] <= meta["context"] - lengths["eval_prompt"]
              and all(re.fullmatch("[0-9a-f]{64}", meta[k]) for k in ("tokenizer", "rendered_prompts")),
              f"{arm}: incomplete tokenizer or decoding record")
        check(meta["torch"].split("+")[0] == run["versions"]["torch"].split("+")[0]
              and meta["transformers"] == run["versions"]["transformers"], f"{arm}: training and inference runtimes differ")
        same_settings = {k: v for k, v in meta.items() if k not in ("arm", "weights", "adapter")}
        if common is None:
            common = same_settings
        check(same_settings == common, f"{arm}: tokenizer, prompts or decoding conditions changed")
        verify_predictions(report, cases)
        check(close_values(comparisons[arm], {"run": meta, "summary": report["summary"]}), f"{arm}: comparison differs")
        model = f"scigraph-{arm}-{(adapter or weights)[:12]}"
        live = verify_agentbench(read(f"eval/{arm}/agentbench.json"), tasks, model, agent_code, packs)
        check(close_values(live_comparisons[arm], live), f"{arm}: agent comparison differs")
    return {"arms": len(ARMS), "grpo_backend": run["grpo_backend"], "offline_cases_per_arm": len(cases), "agent_tasks_per_arm": len(tasks),
            "agent_turns_per_arm": sum(len(t["turns"]) for t in tasks)}


def verify_archive(path):
    with ZipFile(path) as z:
        members = z.namelist()
        check(len(set(members)) == len(members), "Duplicate archive members")
        allowed = {*REQUIRED, *TRAINING_RECORDS, "base_files.json"}
        check(set(members) <= allowed and set(REQUIRED) | {"base_files.json"} <= set(members), "Unexpected archive contents")
        def read(name):
            return json.loads(z.read(name))
        summary = verify_run(read, read("base_files.json"))
        if "dpo_execution.json" in members:
            import resume_stage4
            record = read("dpo_execution.json")
            run = read("experiment.json")
            check(record["implementation"] == {
                "algorithm": "reference_first_supervised_logps",
                "llamafactory": run["versions"]["llamafactory"], "torch": run["versions"]["torch"],
                "upstream_trainer_sha256": resume_stage4.UPSTREAM_TRAINER,
                "runner_sha256": hashlib.sha256(Path(resume_stage4.__file__).read_bytes()).hexdigest(),
                "tile_rows": resume_stage4.ROWS_PER_TILE, "parent_weights": read("merge.complete.json")["weights"],
                "pairs_sha256": run["manifest"]["dpo_pairs_sha256"],
            }, "DPO implementation, parent checkpoint or preference pairs differ")
            steps = read("dpo/trainer_state.json")["global_step"]
            attempts = record["attempts"]
            check(any(isinstance(a.get("first_finished_step"), int) and 0 < a["first_finished_step"] <= steps
                      and a.get("peak_allocated_bytes_at_first_step", 0) > 0 for a in attempts)
                  and attempts[-1].get("last_finished_step") == steps
                  and attempts[-1].get("peak_allocated_bytes", 0) > 0, "Missing completed GPU DPO steps")
            summary["dpo_implementation"] = record["implementation"]["algorithm"]
        return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    export = sub.add_parser("export", help="Verify a completed GPU run and pack only result JSON")
    export.add_argument("--run-dir", type=Path, default=ROOT / "runs/stage4")
    export.add_argument("--base", type=Path, required=True)
    export.add_argument("--out", type=Path, required=True)
    review = sub.add_parser("verify", help="Rescore a returned archive without GPU libraries or weights")
    review.add_argument("archive", type=Path)
    args = parser.parse_args()
    if args.action == "verify":
        summary = verify_archive(args.archive)
    else:
        source = args.run_dir.resolve()
        for name in REQUIRED:
            check((source / name).is_file(), f"Run is incomplete: missing {name}")
        receipt = measure_base(args.base)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.out.parent, prefix=".scigraph-export-") as temp:
            draft = Path(temp) / "results.zip"
            with ZipFile(draft, "w", ZIP_DEFLATED) as z:
                for name in (*REQUIRED, *TRAINING_RECORDS):
                    if (source / name).is_file():
                        z.write(source / name, name)
                z.writestr("base_files.json", json.dumps(receipt, indent=2))
            summary = verify_archive(draft)
            draft.replace(args.out)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
