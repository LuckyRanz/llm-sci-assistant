import json
import os
import re
from datasets import load_dataset

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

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
    "In the given scientific sentence, the head entity is marked with [[ ... ]] and the tail entity is marked with << ... >>. "
    "Classify the semantic relation from the head entity to the tail entity into EXACTLY ONE of the 7 types: "
    "USED-FOR, COMPARE, PART-OF, HYPONYM-OF, FEATURE-OF, CONJUNCTION, EVALUATE-FOR. "
    "Strict rules: 1) Output ONLY a valid JSON object with keys \"head\", \"tail\", \"relation\"; "
    "2) \"head\" and \"tail\" MUST exactly match the marked entities without hallucination; "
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
        out.append({
            "instruction": rec["instruction"],
            "input": rec["input"],
            "output": rec["output"],
        })
    return out

def main():
    ds = load_dataset("hrithikpiyush/scierc")
    seen = set()
    train_data = clean_split(ds["train"], seen)
    val_data = clean_split(ds["validation"], seen)
    test_data = clean_split(ds["test"], seen)

    data_dir = "/root/autodl-tmp/llm-sci-assistant/data"
    for fname, data in [("scierc_train.json", train_data), ("scierc_val.json", val_data), ("scierc_test.json", test_data)]:
        with open(os.path.join(data_dir, fname), "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    info_path = "/root/autodl-tmp/LLaMA-Factory/data/dataset_info.json"
    with open(info_path, "r", encoding="utf-8") as f:
        info = json.load(f)
    info["scierc_train"] = {"file_name": os.path.join(data_dir, "scierc_train.json")}
    info["scierc_val"] = {"file_name": os.path.join(data_dir, "scierc_val.json")}
    with open(info_path, "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)

    print("====== 数据清洗统计（写简历用！）======")
    print(f"原始 -> Train:{len(ds['train'])} | Val:{len(ds['validation'])} | Test:{len(ds['test'])}")
    print(f"清洗去重隔离后 -> Train:{len(train_data)} | Val:{len(val_data)} | Test:{len(test_data)}")
    print("示例输出:", train_data[0]["output"])

if __name__ == "__main__":
    main()
