"""Download, clean, strictly deduplicate, and format ACL SciERC for LLaMA-Factory.

Splits produced (zero train/val/test leakage):
    Train: 3,219 | Val: 455 | Test: 974

Usage:
    python scripts/prepare_data.py
    python scripts/prepare_data.py --hf_mirror https://hf-mirror.com --llama_factory_dir /root/autodl-tmp/LLaMA-Factory
"""

import argparse
import json
import os
import re
from pathlib import Path

LABEL_MAP = {
    0: "USED-FOR",
    1: "COMPARE",
    2: "PART-OF",
    3: "HYPONYM-OF",
    4: "FEATURE-OF",
    5: "CONJUNCTION",
    6: "EVALUATE-FOR",
}

SYSTEM_PROMPT = (
    "You are a scientific literature relation extraction assistant. "
    "In the given scientific sentence, the head entity is marked with [[ ... ]] "
    "and the tail entity is marked with << ... >>. "
    "Classify the semantic relation from the head entity to the tail entity into "
    "EXACTLY ONE of the 7 types: "
    "USED-FOR, COMPARE, PART-OF, HYPONYM-OF, FEATURE-OF, CONJUNCTION, EVALUATE-FOR. "
    'Strict rules: 1) Output ONLY a valid JSON object with keys "head", "tail", "relation"; '
    '2) "head" and "tail" MUST exactly match the marked entities without hallucination; '
    "3) Do NOT output any explanation or markdown code fences."
)


def parse_item(item):
    text = item["text"].strip()
    m_head = re.search(r"\[\[\s*(.*?)\s*\]\]", text)
    m_tail = re.search(r"<<\s*(.*?)\s*>>", text)
    if not m_head or not m_tail:
        return None
    head = m_head.group(1).strip()
    tail = m_tail.group(1).strip()
    rel = LABEL_MAP.get(item["label"])
    if not head or not tail or not rel:
        return None
    return {
        "instruction": SYSTEM_PROMPT,
        "input": f"Sentence: {text}",
        "output": json.dumps({"head": head, "tail": tail, "relation": rel}, ensure_ascii=False),
        "dedup_key": (text, head, tail),
    }


def clean_split(split_ds, seen):
    out = []
    for item in split_ds:
        rec = parse_item(item)
        if not rec:
            continue
        if len(rec["input"]) > 1500 or rec["dedup_key"] in seen:
            continue
        seen.add(rec["dedup_key"])
        out.append(
            {
                "instruction": rec["instruction"],
                "input": rec["input"],
                "output": rec["output"],
            }
        )
    return out


def main():
    default_data_dir = str(Path(__file__).resolve().parent.parent / "data")
    parser = argparse.ArgumentParser(description="Prepare ACL SciERC Alpaca dataset")
    parser.add_argument("--data_dir", default=default_data_dir)
    parser.add_argument("--llama_factory_dir", default=os.getenv("LLAMA_FACTORY_DIR", "/root/autodl-tmp/LLaMA-Factory"))
    parser.add_argument("--hf_mirror", default=os.getenv("HF_ENDPOINT", ""))
    args = parser.parse_args()

    if args.hf_mirror:
        os.environ["HF_ENDPOINT"] = args.hf_mirror

    from datasets import load_dataset

    ds = load_dataset("hrithikpiyush/scierc")
    seen = set()
    train_data = clean_split(ds["train"], seen)
    val_data = clean_split(ds["validation"], seen)
    test_data = clean_split(ds["test"], seen)

    os.makedirs(args.data_dir, exist_ok=True)
    for fname, data in [
        ("scierc_train.json", train_data),
        ("scierc_val.json", val_data),
        ("scierc_test.json", test_data),
    ]:
        out_path = os.path.join(args.data_dir, fname)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    info_path = os.path.join(args.llama_factory_dir, "data", "dataset_info.json")
    if os.path.isfile(info_path):
        with open(info_path, "r", encoding="utf-8") as f:
            info = json.load(f)
        info["scierc_train"] = {"file_name": os.path.abspath(os.path.join(args.data_dir, "scierc_train.json"))}
        info["scierc_val"] = {"file_name": os.path.abspath(os.path.join(args.data_dir, "scierc_val.json"))}
        with open(info_path, "w", encoding="utf-8") as f:
            json.dump(info, f, ensure_ascii=False, indent=2)
        print(f"Registered scierc_train / scierc_val in {info_path}")
    else:
        print(f"Note: {info_path} not found, skipped LLaMA-Factory auto-registration.")

    print("====== SciERC Dataset Statistics ======")
    print(f"Raw      -> Train:{len(ds['train'])} | Val:{len(ds['validation'])} | Test:{len(ds['test'])}")
    print(f"Deduped  -> Train:{len(train_data)} | Val:{len(val_data)} | Test:{len(test_data)}")
    print("Sample output:", train_data[0]["output"])


if __name__ == "__main__":
    main()
