"""Check training and evaluation length budgets with the real checkpoint tokenizer."""
import argparse
import json
from pathlib import Path

from multitask_protocol import ROOT, eval_cases, load_json, native_inputs, render, save_json
from multitask_scoring import tool_text


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokenizer", required=True, type=Path)
    p.add_argument("--data",default=ROOT/"data", type=Path)
    p.add_argument("--output",default=ROOT/"results/stage4_token_lengths.json",type=Path)
    args=p.parse_args()
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(args.tokenizer,local_files_only=True)
    def length(text):
        return len(tok.encode(text,add_special_tokens=False))
    maxima={}
    def record(key, n):
        maxima[key]=max(maxima.get(key,0), n)
    for split in ("train","val"):
        for row in load_json(args.data/"stage4"/f"sft_{split}.json"):
            schemas=json.loads(row["tools"] or "[]")
            chat,tools=native_inputs(row["messages"],schemas)
            text=tok.apply_chat_template(chat,tools=tools or None,tokenize=False,add_generation_prompt=False)
            record("sft_"+split,length(text))
    for row in load_json(args.data/"stage4/preferences.json"):
        schemas=json.loads(row["tools"] or "[]")
        prompt=render(tok,row["messages"],schemas)
        record("rl_prompt",length(prompt))
        for k in ("chosen","rejected"):
            m=row[k]
            text=tool_text(json.loads(m["content"])) if m["role"]=="function_call" else m["content"]
            record("preference_full",length(prompt+text+tok.eos_token))
            if k=="chosen":
                record("rl_reference_completion",length(text+tok.eos_token))
    for c in eval_cases(args.data):
        prompt=render(tok,c["messages"],c["schemas"])
        answer=tool_text(json.loads(c["target"])) if c["task"].startswith("agent_") else c["target"]
        record("eval_prompt",length(prompt))
        record("eval_reference_completion",length(answer+tok.eos_token))
    save_json(args.output,maxima)
    print(json.dumps(maxima,indent=2))
    bounds={"sft_train":3072,"sft_val":3072,"preference_full":3072,"rl_prompt":2048,
            "rl_reference_completion":768,"eval_reference_completion":768,"eval_prompt":4096-768}
    failures={k:(maxima[k],v) for k,v in bounds.items() if maxima[k]>v}
    if failures:
        raise ValueError("A configured token budget is too small: "+str(failures))


if __name__=="__main__":
    main()
