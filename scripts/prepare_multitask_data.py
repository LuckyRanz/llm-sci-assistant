"""Build SciGraph's four-task SFT, held-out evaluation and verifiable GRPO prompts.

Run locally: python scripts/prepare_multitask_data.py --local_only
This reads data/scierc_documents/{train,dev,test}.jsonl (the original SciERC release).
If only legacy marked pairs exist, --local_only can build a sentence-only preview.
The original 32-task AgentBench is never used as training data.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import tarfile
import tempfile

if __name__ == "__main__":
    os.environ["SCIGRAPH_EPHEMERAL_LIBRARY"] = "1"

from distill_agent_trajectories import collect, msg
from multitask_examples import build_agent, build_raft, build_replay, example, visible_cards
from sci_agent import E2E_GRAPH_SYSTEM_PROMPT, ENGINE_CONFIG, parse_marked_sentence
from scierc_passages import load_documents, passages

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "https://nlp.cs.washington.edu/sciIE/data/sciERC_processed.tar.gz"
WEIGHTS = {"graph": 9, "agent": 5, "raft": 3, "replay": 3}


def save_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def fetch_documents(directory):
    import requests
    directory.mkdir(parents=True, exist_ok=True)
    names = {f"processed_data/json/{k}.json": f"{k}.jsonl" for k in ("train", "dev", "test")}
    with requests.get(SOURCE, stream=True, timeout=(15, 60)) as response:
        response.raise_for_status()
        with tarfile.open(fileobj=response.raw, mode="r|gz") as tar:
            for member in tar:
                dest = names.pop(member.name.lstrip("./"), None)
                if dest:
                    if not member.isfile() or member.size > 12_000_000:
                        raise ValueError("Unexpected SciERC archive member")
                    tmp = directory / (dest + ".tmp")
                    tmp.write_bytes(tar.extractfile(member).read())
                    tmp.replace(directory / dest)
                if not names:
                    return
    raise ValueError("SciERC archive is missing required JSON files")


def marked_preview(data):
    groups = {}
    for split in ("test", "val", "train"):
        fname = data / f"scierc_{split}.json"
        if split == "train" and not fname.exists():
            fname = data / "demo_corpus.json"
        pool = {}
        for row in json.loads(fname.read_text(encoding="utf-8")) if fname.exists() else []:
            text = " ".join(parse_marked_sentence(row["input"])["clean"].split())
            key = hashlib.sha256(text.casefold().encode()).hexdigest()
            if any(key in other for other in groups.values()):
                continue
            tr = row.get("output")
            tr = json.loads(tr) if isinstance(tr, str) else tr
            if not tr or any(tr[k] not in text for k in ("head", "tail")):
                continue
            entry = pool.setdefault(key, {"id": key, "source_id": key, "granularity": "sentence",
                "sentence_range": [0, 1], "passage": text, "gold_triples": [], "resolved_mentions": 0})
            if tr not in entry["gold_triples"]:
                entry["gold_triples"].append(tr)
            entry["num_triples"] = len(entry["gold_triples"])
        groups[split] = pool
    if not groups["val"] and len(groups["train"]) > 4:
        for key in sorted(groups["train"])[::5]:
            groups["val"][key] = groups["train"].pop(key)
    if any(not pool for pool in groups.values()):
        raise ValueError("Not enough isolated local training/validation text. Supply scierc_documents or the original marked splits.")
    records = {k: list(v.values()) for k,v in groups.items()}
    docs = {k: [{"doc_key": r["source_id"], "sentences": [r["passage"].split()]} for r in rr] for k,rr in records.items()}
    return docs, records


def stratified(rows, count, rng):
    if count >= len(rows):
        result = list(rows)
        rng.shuffle(result)
        return result
    groups = defaultdict(list)
    for row in rows:
        groups[row["task_type"]].append(row)
    for group in groups.values():
        rng.shuffle(group)
    # Reserve a row of each subtype and every scarce accepted Teacher trajectory.
    picks = []
    for key, group in sorted(groups.items(), key=lambda kv: len(kv[1])):
        keep = len(group) if key == "agent_teacher_distilled" else 1
        for _ in range(min(keep, count - len(picks))):
            picks.append(group.pop())
    spare = [r for group in groups.values() for r in group]
    return picks + rng.sample(spare, count - len(picks))


def rl_examples(rows):
    result = []
    for row in rows:
        messages = row["messages"]
        task = row["task_type"]
        meta = {"source_ids": row["source_ids"], "tools": row["tools"]}
        if task.startswith("graph_"):
            triples = json.loads(messages[-1]["content"])["triples"]
            if len(triples) >= 2:
                result.append({**meta, "task_type": "e2e_graph", "prompt": messages[:2],
                               "passage": messages[1]["content"].removeprefix("Passage: "), "gold_triples": triples})
        elif task.startswith("agent_"):
            for i, m in enumerate(messages):
                if m["role"] == "user":
                    calls = []
                    for after in messages[i + 1:]:
                        if after["role"] in ("user", "assistant"):
                            break
                        if after["role"] == "function_call":
                            calls.append(json.loads(after["content"]))
                    if calls:
                        result.append({**meta, "task_type": "agent_tool_selection", "prompt": messages[:i + 1],
                            "gold_tools": [c["name"] for c in calls], "gold_calls": calls})
    unique = {}
    for row in result:
        key = json.dumps([row["tools"], row["prompt"]], ensure_ascii=False, sort_keys=True)
        if key in unique and unique[key] != row:
            raise ValueError("Conflicting RL gold labels")
        unique[key] = row
    return list(unique.values())


def manifest_entry(filename):
    return {"file_name": filename, "formatting": "sharegpt", "columns": {"messages": "messages", "tools": "tools"},
            "tags": {"role_tag": "role", "content_tag": "content", "system_tag": "system", "user_tag": "user",
                     "assistant_tag": "assistant", "function_tag": "function_call", "observation_tag": "observation"}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", type=Path, default=ROOT / "data")
    parser.add_argument("--documents", type=Path)
    parser.add_argument("--out_dir", type=Path)
    parser.add_argument("--local_only", action="store_true")
    parser.add_argument("--hf_mirror", default="", help="Legacy environment setting for optional HF retrieval models")
    parser.add_argument("--distill_count", type=int, default=0)
    parser.add_argument("--teacher_file", type=Path, default=ROOT / "results" / "teacher_trajectories.json")
    parser.add_argument("--llama_factory_dir", type=Path, default=os.getenv("LLAMA_FACTORY_DIR"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.hf_mirror:
        os.environ["HF_ENDPOINT"] = args.hf_mirror
    if args.distill_count:
        if ENGINE_CONFIG.resolve_active_mode() != "api":
            raise ValueError("A configured Teacher API is required for --distill_count")
        collect(args.teacher_file, args.distill_count)
    # All subsequent supervision is local. No implicit API calls during synthesis.
    ENGINE_CONFIG.update(mode="demo")
    data, dest = args.data_dir, args.out_dir or args.data_dir
    dest.mkdir(parents=True, exist_ok=True)
    src = args.documents or data / "scierc_documents"
    if not args.local_only and not all((src / f"{n}.jsonl").is_file() for n in ("train", "dev", "test")):
        fetch_documents(src)
    official = all((src / f"{n}.jsonl").is_file() for n in ("train", "dev", "test"))
    if official:
        docs = load_documents(src)
        texts = {k: [r for doc in group for r in passages(doc)] for k,group in docs.items()}
    else:
        docs, texts = marked_preview(data)
    teacher = json.loads(args.teacher_file.read_text(encoding="utf-8")) if args.teacher_file.exists() else {"accepted": []}
    rng = random.Random(args.seed)
    manifest = {"source": SOURCE if official else "local marked-sentence preview", "seed": args.seed,
                "sampling": "45/25/15/15 without replacement; train only", "splits": {},
                "teacher_accepted": len(teacher["accepted"]), "teacher_model": teacher.get("model")}
    all_rows, source_sets, prompts = {}, {}, {}
    for split in ("train", "val", "test"):
        spans = texts[split]
        cards = visible_cards(split)
        sentences = [r for r in spans if r["granularity"] == "sentence"]
        graph = [example("graph_" + r["granularity"], [r["source_id"]], E2E_GRAPH_SYSTEM_PROMPT,
                         "Passage: " + r["passage"], json.dumps({"triples": r["gold_triples"]}, ensure_ascii=False)) for r in spans]
        graph_by_prompt = {}
        for g in graph:
            key = g["messages"][1]["content"]
            previous = graph_by_prompt.setdefault(key, g)
            if previous["messages"][-1] != g["messages"][-1]:
                raise ValueError("Inconsistent labels for a graph passage")
        pools = {"graph": list(graph_by_prompt.values()), "agent": build_agent(cards, sentences, args.seed),
                 "raft": build_raft(sentences, args.seed), "replay": build_replay(cards, docs[split])}
        source_sets[split] = {x["doc_key"] for x in docs[split]} | {p["id"] for p in cards}
        if split == "train":
            for row in teacher["accepted"]:
                if not set(row["source_ids"]) <= source_sets[split]:
                    raise ValueError("Teacher row uses held-out papers")
                pools["agent"].append(row)
        for k, pool in pools.items():
            by_input = {}
            for row in pool:
                if not set(row["source_ids"]) <= source_sets[split]:
                    raise ValueError("Held-out source in " + k)
                key = json.dumps([row["tools"], row["messages"][:-1]], sort_keys=True, ensure_ascii=False)
                previous = by_input.setdefault(key, row)
                if previous["messages"][-1] != row["messages"][-1]:
                    raise ValueError("Conflicting labels for a prompt in " + k)
            pools[k] = list(by_input.values())
        if split == "train":
            units = min(len(pools[k]) // v for k,v in WEIGHTS.items())
            # A small legacy preview can have fewer than nine graph rows.
            if units:
                sampled = {k: stratified(pools[k], units * w, rng) for k,w in WEIGHTS.items()}
            else:
                sampled = pools
        else:
            sampled = pools  # Evaluate the natural distribution. Never replicate validation/test examples.
        rows = [r for group in sampled.values() for r in group]
        rng.shuffle(rows)
        all_rows[split] = rows
        prompts[split] = {json.dumps([r["tools"], r["messages"][:-1]], ensure_ascii=False, sort_keys=True) for r in rows}
        manifest["splits"][split] = {"documents": len(docs[split]), "sentences": len(sentences),
            "paragraphs": len(spans)-len(sentences), "positive_sentences": sum(bool(r["gold_triples"]) for r in sentences),
            "sentence_gold_triples": sum(r["num_triples"] for r in sentences),
            "paragraph_coref_substitutions": sum(r["resolved_mentions"] for r in spans),
            "source_cards": [p["id"] for p in cards], "available": {k: len(v) for k,v in pools.items()},
            "selected": {k: len(v) for k,v in sampled.items()}, "sft_rows": len(rows),
            "by_type": dict(sorted(Counter(r["task_type"] for r in rows).items()))}
    manifest["overlap"] = {}
    for a,b in [("train","val"), ("train","test"), ("val","test")]:
        common = {"source_ids": len(source_sets[a] & source_sets[b]), "sft_prompts": len(prompts[a] & prompts[b])}
        if any(common.values()):
            raise ValueError(f"Cross-split leakage {a}/{b}: {common}")
        manifest["overlap"][f"{a}-{b}"] = common
    rl = rl_examples(all_rows["train"])
    manifest["grpo_rows"] = len(rl)
    # Publish only after all validation checks have passed. Dataset metadata is written last.
    for split, rows in all_rows.items():
        save_json(dest / f"multitask_sft_{split}.json", rows)
    positive_test = [r for r in texts["test"] if r["granularity"] == "sentence" and r["num_triples"]]
    save_json(dest / "e2e_scierc_test.json", positive_test)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=dest, delete=False) as f:
        for row in rl:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    Path(f.name).replace(dest / "grpo_rlvr_prompts.jsonl")
    info = {f"scigraph_multitask_{s}":manifest_entry(f"multitask_sft_{s}.json") for s in all_rows}
    local_info = dest / "dataset_info.json"
    registered_here = json.loads(local_info.read_text(encoding="utf-8")) if local_info.exists() else {}
    registered_here.update(info)
    save_json(local_info, registered_here)
    if args.llama_factory_dir:
        p = args.llama_factory_dir / "data" / "dataset_info.json"
        if p.is_file():
            registered = json.loads(p.read_text(encoding="utf-8"))
            for k,v in info.items():
                registered[k] = {**v, "file_name": str((dest / v["file_name"]).resolve())}
            save_json(p, registered)
    save_json(dest / "multitask_manifest.json", manifest)
    for name, m in manifest["splits"].items():
        print(f"{name}: {m['documents']} documents, {m['sft_rows']} SFT rows {m['selected']}")
    print(f"GRPO: {len(rl)} prompts; split source IDs and SFT prompts verified disjoint")


if __name__ == "__main__":
    main()

