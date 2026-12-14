"""Greedy multi-task benchmark with resumable, model-bound predictions."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sqlite3

from benchmarks import VALID_RELS
from multitask_protocol import ROOT, eval_cases, load_json, render, save_json, signature, weight_digest
from multitask_scoring import f1, score_case

ARMS = ("base", "sft", "dpo", "grpo")


def aggregate(scored):
    groups = defaultdict(list)
    per_tool = defaultdict(list)
    confusion = Counter()
    for case, raw, scores in scored:
        name = case["task"]
        groups[name].append(scores)
        if name.startswith("agent_"):
            groups["agent_all"].append(scores)
            per_tool[json.loads(case["target"])["name"]].append(scores["name_f1"])
        if name == "marked_relation":
            try:
                pred = json.loads(raw)
            except ValueError:
                pred = None
            label = pred.get("relation") if isinstance(pred, dict) else None
            confusion[json.loads(case["target"])["relation"], str(label)] += 1
    summary = {}
    for kind, rows in sorted(groups.items()):
        stats = {"count":len(rows)}
        for key in rows[0]:
            if key not in {"tp","fp","fn","reward"}:
                stats[key] = sum(r[key] for r in rows) / len(rows)
        if "tp" in rows[0]:
            totals = [sum(r[k] for r in rows) for k in ("tp","fp","fn")]
            stats.update(zip(("tp","fp","fn"), totals))
            stats["micro_set_f1"] = f1(*totals)
        summary[kind] = stats
    if per_tool:
        per_name = {k:sum(v)/len(v) for k,v in sorted(per_tool.items())}
        summary["agent_all"]["name_f1_by_gold_tool"] = per_name
        summary["agent_all"]["tool_balanced_name_f1"] = sum(per_name.values()) / len(per_name)
    if confusion:
        by_label = []
        for rel in sorted(VALID_RELS):
            tp = confusion[rel, rel]
            fp = sum(n for (g,p),n in confusion.items() if p == rel and g != rel)
            fn = sum(n for (g,p),n in confusion.items() if g == rel and p != rel)
            by_label.append(f1(tp, fp, fn) if tp+fp+fn else 0)
        summary["marked_relation"]["macro_f1_7"] = sum(by_label)/len(by_label)
    return summary


def select_cases(data, limit):
    cases = eval_cases(data)
    if not limit:
        return cases
    if limit < 1:
        raise ValueError("Subset size must be positive")
    counts = Counter()
    selected = []
    for c in cases:
        counts[c["task"]] += 1
        if counts[c["task"]] <= limit:
            selected.append(c)
    return selected


def open_journal(directory, spec):
    directory.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(directory / "predictions.sqlite", timeout=30)
    db.execute("CREATE TABLE IF NOT EXISTS metadata (id INTEGER PRIMARY KEY, spec TEXT NOT NULL)")
    db.execute("CREATE TABLE IF NOT EXISTS predictions (id TEXT PRIMARY KEY, raw TEXT NOT NULL)")
    with db:
        db.execute("INSERT OR IGNORE INTO metadata VALUES (1, ?)", (json.dumps(spec, sort_keys=True),))
    if json.loads(db.execute("SELECT spec FROM metadata WHERE id=1").fetchone()[0]) != spec:
        db.close()
        raise ValueError("Existing run used different weights, tokenizer, data, evaluator or decoding settings")
    return db


def run(args):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if args.batch_size < 1 or min(args.max_new,args.context) < 1:
        raise ValueError("Invalid batch or token budget")
    if bool(args.adapter) != (args.arm in ("dpo","grpo")):
        raise ValueError("Base and SFT use full checkpoints. DPO and GRPO use the merged SFT plus their own adapter.")
    cases = select_cases(args.data, args.limit_per_task)
    full_manifest = load_json(args.data / "stage4/manifest.json")
    if not args.limit_per_task and signature(cases) != full_manifest["heldout_sha256"]:
        raise ValueError("Held-out data changed since training preparation")
    tok = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    prompts = {c["id"]:render(tok, c["messages"], c["schemas"]) for c in cases}
    script_dir = Path(__file__).resolve().parent
    scorer = signature([(script_dir / f).read_text(encoding="utf-8") for f in
                        ("eval_multitask_7b.py","multitask_scoring.py","multitask_protocol.py","benchmarks.py")])
    device = args.device if args.device != "auto" else "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float32 if device == "cpu" else torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    spec = {"arm":args.arm, "weights":weight_digest(args.model), "adapter":weight_digest(args.adapter, True) if args.adapter else None,
            "cases":signature(cases), "rendered_prompts":signature(prompts), "scorer":scorer,
            "tokenizer":signature([tok.backend_tokenizer.to_str(),tok.chat_template,tok.special_tokens_map]),
            "count":len(cases), "subset":args.limit_per_task, "max_new":args.max_new, "context":args.context,
            "decoding":"greedy", "dtype":str(dtype), "device_type":device,
            "batch_size":args.batch_size, "torch":str(torch.__version__), "transformers":transformers.__version__}
    directory = args.out / args.arm
    db = open_journal(directory, spec)
    try:
        known = {r[0] for r in db.execute("SELECT id FROM predictions")}
        pending = [c for c in cases if c["id"] not in known]
        if pending:
            model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype, local_files_only=True)
            if args.adapter:
                from peft import PeftModel
                model = PeftModel.from_pretrained(model, args.adapter, is_trainable=False)
            model = model.to(device).eval()
            context = min(args.context, model.config.max_position_embeddings)
            for pos in range(0,len(pending),args.batch_size):
                batch = pending[pos:pos+args.batch_size]
                inputs = tok([prompts[c["id"]] for c in batch], padding=True, add_special_tokens=False, return_token_type_ids=False,
                             return_tensors="pt").to(device)
                width = inputs.input_ids.shape[1]
                if width + args.max_new > context:
                    raise ValueError(f"Context overflow; input {width}, generation {args.max_new}, limit {context}")
                with torch.inference_mode():
                    output = model.generate(**inputs, do_sample=False, num_beams=1, max_new_tokens=args.max_new,
                                            pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
                # Preserve Qwen tool envelopes, decode only the generated suffix.
                texts = tok.batch_decode(output[:,width:], skip_special_tokens=False)
                ends = [t for t in (tok.eos_token,tok.pad_token) if t]
                for i,text in enumerate(texts):
                    for end in ends:
                        text = text.split(end,1)[0]
                    texts[i] = text.strip()
                with db:
                    db.executemany("INSERT OR IGNORE INTO predictions VALUES (?,?)",
                                   [(c["id"],t) for c,t in zip(batch,texts)])
                if pos % (20*args.batch_size) == 0:
                    print(f"{args.arm}: {len(known)+pos+len(batch)}/{len(cases)}",flush=True)
        answers = dict(db.execute("SELECT id,raw FROM predictions"))
        if set(answers) != {c["id"] for c in cases}:
            raise ValueError("Incomplete or foreign predictions")
        results = [(c, answers[c["id"]], score_case(c,answers[c["id"]])) for c in cases]
        save_json(directory / "report.json", {"run":spec, "summary":aggregate(results),
            "records":[{"id":c["id"],"task":c["task"],"raw":raw,"metrics":scores} for c,raw,scores in results]})
        print(f"{args.arm}: completed {len(cases)} cases in {directory}")
    finally:
        db.close()


def compare(args):
    reports = {name:load_json(args.out/name/"report.json") for name in ARMS}
    reference = reports["base"]["run"]
    for name, rec in reports.items():
        run_meta = rec["run"]
        if run_meta["arm"] != name or len(rec["records"]) != run_meta["count"]:
            raise ValueError("Incomplete or mislabeled arm: "+name)
        for key in reference.keys() - {"arm","weights","adapter"}:
            if run_meta[key] != reference[key]:
                raise ValueError(f"Arms differ in {key}: {name}")
        if run_meta["subset"] and not args.allow_subset:
            raise ValueError("Subset results require --allow-subset")
    sft = reports["sft"]["run"]["weights"]
    if any(reports[k]["run"]["weights"] != sft for k in ("dpo","grpo")):
        raise ValueError("DPO and GRPO were evaluated on different SFT parents")
    if reports["dpo"]["run"]["adapter"] == reports["grpo"]["run"]["adapter"]:
        raise ValueError("DPO and GRPO have the same adapter")
    save_json(args.out / "comparison.json", {k:{"run":r["run"],"summary":r["summary"]} for k,r in reports.items()})
    print(args.out / "comparison.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    rr = sub.add_parser("run")
    rr.add_argument("--arm",choices=ARMS,required=True)
    rr.add_argument("--model",type=Path,required=True)
    rr.add_argument("--tokenizer",type=Path,required=True)
    rr.add_argument("--adapter",type=Path)
    rr.add_argument("--data",type=Path,default=ROOT/"data")
    rr.add_argument("--out",type=Path,default=ROOT/"results/stage4")
    rr.add_argument("--limit-per-task",type=int)
    rr.add_argument("--device",choices=["cpu","cuda","auto"],default="auto")
    rr.add_argument("--batch-size",type=int,default=1)
    rr.add_argument("--max-new",type=int,default=768)
    rr.add_argument("--context",type=int,default=4096)
    rr.set_defaults(fn=run)
    cc = sub.add_parser("compare")
    cc.add_argument("--out",type=Path,default=ROOT/"results/stage4")
    cc.add_argument("--allow-subset",action="store_true")
    cc.set_defaults(fn=compare)
    opts=parser.parse_args()
    opts.fn(opts)


if __name__ == "__main__":
    main()
