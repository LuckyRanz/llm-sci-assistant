"""Unified greedy-decoding evaluator for Base & LoRA SFT models on ACL SciERC.

Computes 5 reproducible metrics on the 974-sample held-out test set:
    1. Strict JSON validity
    2. Entity Exact match (zero-hallucination rate)
    3. Relation Accuracy
    4. 7-class Relation Macro-F1
    5. Strict End-to-End Accuracy (all three correct)

Usage:
    python scripts/eval_model.py --out_file results/pred_base.jsonl
    python scripts/eval_model.py --lora_path saves/qwen25_7b_lora_r16 --out_file results/pred_sft_r16.jsonl
"""

import argparse
import json
import os
import time
from pathlib import Path

import torch
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

LABELS = [
    "USED-FOR",
    "COMPARE",
    "PART-OF",
    "HYPONYM-OF",
    "FEATURE-OF",
    "CONJUNCTION",
    "EVALUATE-FOR",
]


def compute_macro_f1(y_true, y_pred):
    f1s = []
    for lbl in LABELS:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p == lbl)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lbl and p == lbl)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p != lbl)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        f1s.append(f1)
    return sum(f1s) / len(f1s)


def main():
    default_test = str(Path(__file__).resolve().parent.parent / "data" / "scierc_test.json")
    parser = argparse.ArgumentParser(description="Evaluate Qwen2.5-7B / LoRA on SciERC")
    parser.add_argument("--base_model", default="/root/autodl-tmp/models/Qwen2.5-7B-Instruct")
    parser.add_argument("--lora_path", default=None)
    parser.add_argument("--test_file", default=default_test)
    parser.add_argument("--out_file", required=True)
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()

    with open(args.test_file, "r", encoding="utf-8") as f:
        test_data = json.load(f)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model, torch_dtype=torch.bfloat16, device_map="auto"
    )
    if args.lora_path:
        print(f"Loading LoRA adapter: {args.lora_path}")
        model = PeftModel.from_pretrained(model, args.lora_path)
    model.eval()

    prompts = []
    for item in test_data:
        msgs = [
            {"role": "system", "content": item["instruction"]},
            {"role": "user", "content": item["input"]},
        ]
        prompts.append(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

    t0 = time.time()
    preds_raw = []
    for i in tqdm(range(0, len(prompts), args.batch_size), desc="Evaluating"):
        batch = prompts[i : i + args.batch_size]
        inputs = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(model.device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=96,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        gen_ids = outputs[:, inputs["input_ids"].shape[1] :]
        preds_raw.extend(tokenizer.batch_decode(gen_ids, skip_special_tokens=True))
    elapsed = time.time() - t0

    strict_json_ok = 0
    entity_exact_ok = 0
    y_true, y_pred = [], []
    records = []

    for item, raw in zip(test_data, preds_raw):
        gold = json.loads(item["output"])
        y_true.append(gold["relation"])
        raw_s = raw.strip()
        parsed = None
        is_strict_json = False
        try:
            parsed = json.loads(raw_s)
            if isinstance(parsed, dict) and {"head", "tail", "relation"}.issubset(parsed.keys()):
                is_strict_json = True
        except Exception:
            pass

        if is_strict_json:
            strict_json_ok += 1
            pred_rel = str(parsed.get("relation", "")).strip().upper()
            ent_ok = parsed.get("head") == gold["head"] and parsed.get("tail") == gold["tail"]
            if ent_ok:
                entity_exact_ok += 1
        else:
            pred_rel = "INVALID"
            ent_ok = False

        y_pred.append(pred_rel)
        records.append(
            {
                "input": item["input"],
                "gold": gold,
                "pred_raw": raw_s,
                "strict_json": is_strict_json,
                "entity_exact": ent_ok,
                "correct": bool(is_strict_json and pred_rel == gold["relation"] and ent_ok),
            }
        )

    n = len(test_data)
    acc = sum(1 for t, p in zip(y_true, y_pred) if t == p) / n
    strict_e2e = sum(1 for r in records if r["correct"]) / n
    macro_f1 = compute_macro_f1(y_true, y_pred)

    out_dir = os.path.dirname(args.out_file)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out_file, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("\n================ Evaluation Results ================")
    print(f"Samples: {n} | Wall Time: {elapsed:.1f}s")
    print(f"Strict JSON Validity:   {strict_json_ok / n * 100:.2f}%")
    print(f"Entity Exact Match:     {entity_exact_ok / n * 100:.2f}%")
    print(f"Relation Accuracy:      {acc * 100:.2f}%")
    print(f"Relation Macro-F1:      {macro_f1 * 100:.2f}%")
    print(f"Strict End-to-End Acc:  {strict_e2e * 100:.2f}%")
    print("====================================================")


if __name__ == "__main__":
    main()
