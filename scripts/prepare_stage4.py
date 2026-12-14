"""Prepare matched DPO/GRPO prompts from the frozen training split and register SFT."""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

from benchmarks import VALID_RELS
from multitask_protocol import ROOT, eval_cases, load_json, save_json, signature
from multitask_scoring import canonical, fractional_reward, tool_text


def training_view(rows):
    fixed = 0
    for row in rows:
        if row["task_type"] == "agent_compare_gap":
            msgs = row["messages"]
            # Old gap observations expose missing template fields as "None". Retain supervised
            # decisions through the final real tool call, dropping only the broken observation/answer.
            if "：None" in msgs[-1]["content"]:
                if [m["role"] for m in msgs[-3:]] != ["function_call", "observation", "assistant"]:
                    raise ValueError("Unexpected gap-record layout")
                row["messages"] = msgs[:-2]
                fixed += 1
    return fixed


def preference(row, other_sentences, rng):
    if row["task_type"] == "e2e_graph":
        triples = row["gold_triples"]
        wrong = [dict(t) for t in triples]
        i = rng.randrange(len(wrong))
        if rng.random() < 0.5:
            wrong.pop(i)
        else:
            used = {t["relation"] for t in triples if (t["head"], t["tail"]) == (wrong[i]["head"], wrong[i]["tail"])}
            labels = sorted(VALID_RELS - used)
            if labels:
                wrong[i]["relation"] = rng.choice(labels)
            else:
                wrong.pop(i)
        good = {"role":"assistant","content":json.dumps({"triples": triples}, ensure_ascii=False)}
        bad = {"role":"assistant","content":json.dumps({"triples": wrong}, ensure_ascii=False)}
        chosen, rejected = good["content"], bad["content"]
    else:
        call = row["gold_calls"][0]
        offered = {t["name"] for t in json.loads(row["tools"])}
        if call["name"] == "extract_sci_relation" and rng.random() < 0.5:
            text = rng.choice(other_sentences)
            while text == call["arguments"]["sentence"]:
                text = rng.choice(other_sentences)
            neg = {"name": call["name"], "arguments": {"sentence": text}}
        elif call["name"] != "list_library_papers" and "list_library_papers" in offered:
            neg = {"name":"list_library_papers", "arguments":{}}
        elif "extract_sci_relation" in offered:
            neg = {"name":"extract_sci_relation", "arguments":{"sentence":rng.choice(other_sentences)}}
        else:
            neg = {"name":"search_paper_sections", "arguments":{"query":"研究方法","top_k":1}}
        if neg["name"] not in offered:
            raise ValueError("Negative must use an offered tool")
        good = {"role":"function_call","content":json.dumps(call, ensure_ascii=False)}
        bad = {"role":"function_call","content":json.dumps(neg, ensure_ascii=False)}
        chosen, rejected = tool_text(call), tool_text(neg)
    if fractional_reward(chosen, row) != 1.0 or fractional_reward(rejected, row) >= 1.0:
        raise ValueError("Invalid preference ordering")
    return {"messages":row["prompt"], "tools":row["tools"], "chosen":good, "rejected":bad}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    data = args.data
    dst = data / "stage4"
    splits = {k: load_json(data / f"multitask_sft_{k}.json") for k in ("train","val","test")}
    train_ids = {s for row in splits["train"] for s in row["source_ids"]}
    held = {s for k in ("val","test") for row in splits[k] for s in row["source_ids"]}
    if train_ids & held:
        raise ValueError("Training and held-out data share a source")
    rl = [json.loads(l) for l in (data / "grpo_rlvr_prompts.jsonl").read_text(encoding="utf-8").splitlines()]
    seen = set()
    for row in rl:
        if not row["source_ids"] or not set(row["source_ids"]) <= train_ids:
            raise ValueError("RL data did not come exclusively from training sources")
        key = signature([row["prompt"], row["tools"]])
        if key in seen:
            raise ValueError("Duplicate RL prompt")
        seen.add(key)
    sentences = sorted({t["gold_calls"][0]["arguments"]["sentence"] for t in rl
                        if t["task_type"] == "agent_tool_selection" and t["gold_calls"][0]["name"] == "extract_sci_relation"})
    if len(sentences) < 2:
        raise ValueError("Need distinct training sentences for argument negatives")
    rng = random.Random(42)
    pairs = [preference(r, sentences, rng) for r in rl]
    corrected = {}
    registry = {}
    existing = load_json(data / "dataset_info.json")
    for split in ("train","val"):
        corrected[split] = training_view(splits[split])
        name = "scigraph_sft_" + split
        registry[name] = dict(existing["scigraph_multitask_" + split], file_name=f"sft_{split}.json")
        save_json(dst / f"sft_{split}.json", splits[split])
    registry["scigraph_dpo"] = dict(registry["scigraph_sft_train"], file_name="preferences.json", ranking=True,
        columns={"messages":"messages", "tools":"tools", "chosen":"chosen", "rejected":"rejected"})
    save_json(dst / "preferences.json", pairs)
    save_json(dst / "dataset_info.json", registry)
    cases = eval_cases(data)
    manifest = {"seed":42, "sft_rows":{k:len(v) for k,v in splits.items()}, "shortened_gap_rows":corrected,
                "preference_pairs":len(pairs), "preference_origin":"deterministic training-only corruptions",
                "rl_prompt_types":dict(Counter(r["task_type"] for r in rl)), "prompt_ids_sha256":signature(sorted(seen)),
                "ordered_rl_data_sha256":signature(rl), "dpo_pairs_sha256":signature(pairs),
                "heldout_cases":dict(sorted(Counter(c["task"] for c in cases).items())),
                "heldout_total":len(cases), "heldout_sha256":signature(cases)}
    save_json(dst / "manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
