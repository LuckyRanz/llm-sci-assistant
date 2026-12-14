"""Audit a built SciGraph dataset against the original document-level SciERC release."""
import json
from itertools import combinations
import os
from pathlib import Path
import re
import sys
from collections import Counter

os.environ["SCI_MODE"] = "demo"
os.environ["SCIGRAPH_EPHEMERAL_LIBRARY"] = "1"
root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "scripts"))
from distill_agent_trajectories import check_call
from sci_agent import verify_multi_triple_extraction
from multitask_examples import CARD_FIELDS

data = root / "data"
load = lambda p: json.loads(p.read_text(encoding="utf-8"))
manifest = load(data / "multitask_manifest.json")
benchmark = load(data / "agent_eval_benchmark.json")
normalize = lambda s: " ".join(s.casefold().split())
bench_inputs = {normalize(t) for task in benchmark for t in task["turns"]}
report = {"splits": {}, "source": manifest["source"]}
source_ids, source_sents, prompts = {}, {}, {}
for split, source in [("train","train"),("val","dev"),("test","test")]:
    docs = [json.loads(l) for l in (data / "scierc_documents" / (source + ".jsonl")).open(encoding="utf-8")]
    expected_ids = {d["doc_key"] for d in docs} | set(manifest["splits"][split]["source_cards"])
    source_ids[split] = expected_ids
    doc_sentences = {d["doc_key"]:[" ".join(s) for s in d["sentences"]] for d in docs}
    source_sents[split] = {normalize(s) for text in doc_sentences.values() for s in text}
    rows = load(data / ("multitask_sft_" + split + ".json"))
    unique = set()
    tools = Counter()
    types = Counter()
    num_calls = 0
    exact_bench_prompts = 0
    for r in rows:
        assert set(r["source_ids"]) <= expected_ids
        msgs = r["messages"]
        assert msgs[0]["role"]=="system" and len(msgs)%2==1 and msgs[-1]["role"] in ("assistant","function_call")
        for i,m in enumerate(msgs[1:]):
            assert m["role"] in (("user","observation") if i%2==0 else ("assistant","function_call"))
            assert isinstance(m["content"],str) and m["content"].strip()
            assert "<think>" not in m["content"].lower()
            if m["role"]=="user" and normalize(m["content"]) in bench_inputs:
                exact_bench_prompts += 1
            if m["role"]=="function_call":
                call = json.loads(m["content"])
                schemas = {s["name"] for s in json.loads(r["tools"])}
                check_call(call["name"], call["arguments"], len(r["source_ids"]), schemas)
                tools[call["name"]] += 1
                num_calls += 1
        key = json.dumps([r["tools"], msgs[:-1]], sort_keys=True, ensure_ascii=False)
        assert key not in unique
        unique.add(key)
        task = r["task_type"]
        types[task]+=1
        if task.startswith("graph_"):
            passage = msgs[1]["content"].split("Passage: ",1)[1]
            assert "[[" not in passage and "<<" not in passage
            assert passage in " ".join(doc_sentences[r["source_ids"][0]])
            assert verify_multi_triple_extraction(msgs[-1]["content"], passage)["passed"]
        if task.startswith("raft_"):
            refs = re.findall(r"^\[(\d+)\] ([^\s]+) \| (.+)$",msgs[1]["content"],re.M)
            assert len(refs)>=4 and all(text in doc_sentences[did] for n,did,text in refs)
            cites = [int(x) for x in re.findall(r"\[(\d+)\]",msgs[-1]["content"])]
            if task == "raft_cited_qa":
                assert len(cites)==1
                n = cites[0]-1
                assert 0<=n<len(refs) and refs[n][1] == r["source_ids"][0]
                spans = msgs[-1]["content"].rsplit(" [",1)[0].split("、")
                assert all(s in refs[n][2] for s in spans)
            elif task == "raft_misattribution":
                assert len(cites)==2 and refs[cites[0]-1][1]!=r["source_ids"][0] and refs[cites[1]-1][1]==r["source_ids"][0]
            else:
                assert not cites and all(did!=r["source_ids"][0] for n,did,text in refs)
        if task=="replay_reading_card":
            assert set(json.loads(msgs[-1]["content"])) == set(CARD_FIELDS)
    assert len(tools)==7 and exact_bench_prompts==0
    prompts[split] = unique
    report["splits"][split]={"rows":len(rows),"valid_function_calls":num_calls, "tools_covered":len(tools),
                              "agentbench_exact_prompt_matches":exact_bench_prompts,
                              "raft_cited":types["raft_cited_qa"],"raft_no_evidence":types["raft_abstain"],
                              "raft_false_attribution":types["raft_misattribution"]}
report["overlap"]={}
for a,b in combinations(source_ids,2):
    overlap=[len(s[a]&s[b]) for s in [source_ids,source_sents,prompts]]
    assert overlap==[0,0,0]
    report["overlap"][f"{a}-{b}"]=dict(zip(["source_id","normalized_sentence","sft_prompt"],overlap))
rl=[json.loads(l) for l in (data/"grpo_rlvr_prompts.jsonl").open(encoding="utf-8")]
assert all(set(r["source_ids"]) <= source_ids["train"] for r in rl)
report["grpo_train_only"] = len(rl)
held=load(data/"e2e_scierc_test.json")
assert len(held)==397 and sum(r["num_triples"] for r in held)==974
report["positive_test_sentences"]=len(held)
report["positive_test_triples"]=sum(r["num_triples"] for r in held)
teacher=load(root/"results"/"teacher_trajectories.json")
for row in teacher["accepted"]:
    quote=row["messages"][-1]["content"].split("」[")[0][1:]
    assert any(quote in m["content"] for m in row["messages"] if m["role"]=="observation")
report["teacher_attempted"]=len(teacher["attempts"]);report["teacher_accepted"]=len(teacher["accepted"])
amounts = manifest["splits"]["train"]["selected"]
assert len({amounts[k] / w for k,w in {"graph":9,"agent":5,"raft":3,"replay":3}.items()}) == 1
(root/"results"/"step3_data_audit.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
print(json.dumps(report,ensure_ascii=False))

