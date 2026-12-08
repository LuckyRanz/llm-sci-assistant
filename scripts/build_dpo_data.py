"""Build a leakage-free DPO preference dataset from SciERC train + val splits.

Combines:
1. On-policy hard negatives mined from a running OpenAI-compatible vLLM endpoint
   on ``scierc_train.json`` + ``scierc_val.json`` (strictly excluding ``scierc_test.json``).
2. Confusable minority-relation negatives (non-USED-FOR classes) to test Macro-F1 balancing.

Note on empirical ablation (RTX 4090, ACL SciERC Test n=974):
    In this short (~20-token) deterministic single-label JSON task, ``chosen`` and
    ``rejected`` share ~95% identical prefixes, causing sequence-level DPO likelihood
    displacement and minority-class prior shift (Relation Acc 89.32% -> 87.68%,
    Macro-F1 82.53% -> 81.82%). SFT (LoRA r=16, all) + Merge + vLLM FP8 therefore
    remains the selected production model.

Usage:
    python scripts/build_dpo_data.py \\
        --model /root/autodl-tmp/models/Qwen2.5-7B-SciERC-Merged \\
        --data-dir data \\
        --api-url http://127.0.0.1:8000/v1/chat/completions
"""

import argparse
import asyncio
import json
import os
import random
from typing import Any, Dict, List

import aiohttp

CONFUSE_MAP: Dict[str, List[str]] = {
    "USED-FOR": ["PART-OF", "FEATURE-OF", "EVALUATE-FOR"],
    "COMPARE": ["CONJUNCTION", "USED-FOR"],
    "PART-OF": ["FEATURE-OF", "HYPONYM-OF", "USED-FOR"],
    "HYPONYM-OF": ["PART-OF", "FEATURE-OF", "CONJUNCTION"],
    "FEATURE-OF": ["PART-OF", "USED-FOR", "EVALUATE-FOR"],
    "CONJUNCTION": ["COMPARE", "HYPONYM-OF"],
    "EVALUATE-FOR": ["USED-FOR", "FEATURE-OF"],
}


async def call_one(
    session: aiohttp.ClientSession,
    sem: asyncio.Semaphore,
    api_url: str,
    model_name: str,
    item: Dict[str, Any],
) -> str:
    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": item["instruction"]},
            {"role": "user", "content": item["input"]},
        ],
        "max_tokens": 96,
        "temperature": 0.0,
    }
    async with sem:
        async with session.post(api_url, json=payload) as resp:
            resp.raise_for_status()
            res = await resp.json()
            return res["choices"][0]["message"]["content"].strip()


async def build_dataset(args: argparse.Namespace) -> None:
    train_path = os.path.join(args.data_dir, "scierc_train.json")
    val_path = os.path.join(args.data_dir, "scierc_val.json")
    with open(train_path, encoding="utf-8") as f:
        train_data = json.load(f)
    with open(val_path, encoding="utf-8") as f:
        val_data = json.load(f)

    # Strictly exclude scierc_test.json to guarantee zero test leakage.
    pool = train_data + val_data
    print(f"Mining on-policy hard negatives on train+val ({len(pool)} samples)...")

    sem = asyncio.Semaphore(args.concurrency)
    timeout = aiohttp.ClientTimeout(total=args.timeout)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        preds = await asyncio.gather(
            *[call_one(session, sem, args.api_url, args.model, x) for x in pool]
        )

    dpo_pairs: List[Dict[str, str]] = []
    real_hard = 0

    # 1) On-policy hard negatives (samples the SFT model actually got wrong)
    for item, raw in zip(pool, preds):
        gold = json.loads(item["output"])
        is_ok = False
        try:
            obj = json.loads(raw)
            if (
                obj.get("head") == gold["head"]
                and obj.get("tail") == gold["tail"]
                and str(obj.get("relation", "")).upper() == gold["relation"]
            ):
                is_ok = True
        except Exception:
            pass

        if not is_ok and raw:
            dpo_pairs.append(
                {
                    "instruction": item["instruction"],
                    "input": item["input"],
                    "chosen": item["output"],
                    "rejected": raw,
                }
            )
            real_hard += 1

    # 2) Confusable minority-class negatives (non-USED-FOR)
    random.seed(args.seed)
    minority = [x for x in pool if json.loads(x["output"])["relation"] != "USED-FOR"]
    random.shuffle(minority)
    for item in minority[: args.minority_negatives]:
        gold = json.loads(item["output"])
        wrong_rel = random.choice(CONFUSE_MAP[gold["relation"]])
        rej = json.dumps(
            {"head": gold["head"], "tail": gold["tail"], "relation": wrong_rel},
            ensure_ascii=False,
        )
        dpo_pairs.append(
            {
                "instruction": item["instruction"],
                "input": item["input"],
                "chosen": item["output"],
                "rejected": rej,
            }
        )

    random.shuffle(dpo_pairs)
    out_path = os.path.abspath(args.out_file or os.path.join(args.data_dir, "scierc_dpo.json"))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(dpo_pairs, f, ensure_ascii=False, indent=2)

    # Optionally register ranking dataset in LLaMA-Factory dataset_info.json
    if args.dataset_info and os.path.isfile(args.dataset_info):
        with open(args.dataset_info, encoding="utf-8") as f:
            info = json.load(f)
        info["scierc_dpo"] = {
            "file_name": out_path,
            "ranking": True,
            "columns": {
                "prompt": "instruction",
                "query": "input",
                "chosen": "chosen",
                "rejected": "rejected",
            },
        }
        with open(args.dataset_info, "w", encoding="utf-8") as f:
            json.dump(info, f, ensure_ascii=False, indent=2)
        print(f"Registered 'scierc_dpo' in {args.dataset_info}")

    print(
        f"DPO dataset saved to {out_path}: total={len(dpo_pairs)} pairs "
        f"(on-policy hard negatives={real_hard}, minority confusable={len(dpo_pairs) - real_hard})"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build SciERC DPO preference pairs (train+val only).")
    parser.add_argument(
        "--model",
        "--model_path",
        dest="model",
        default="models/Qwen2.5-7B-SciERC-Merged",
        help="Model ID served by the OpenAI-compatible vLLM endpoint.",
    )
    parser.add_argument(
        "--api_url",
        "--api-url",
        dest="api_url",
        default="http://127.0.0.1:8000/v1/chat/completions",
        help="Chat completions endpoint URL.",
    )
    parser.add_argument(
        "--data_dir",
        "--data-dir",
        dest="data_dir",
        default="data",
        help="Directory containing scierc_train.json and scierc_val.json.",
    )
    parser.add_argument(
        "--out_file",
        "--out-file",
        dest="out_file",
        default="",
        help="Output JSON file path (default: <data_dir>/scierc_dpo.json).",
    )
    parser.add_argument(
        "--dataset_info",
        "--dataset-info",
        dest="dataset_info",
        default="",
        help="Optional path to LLaMA-Factory data/dataset_info.json to auto-register scierc_dpo.",
    )
    parser.add_argument("--concurrency", type=int, default=32, help="Concurrent HTTP requests.")
    parser.add_argument(
        "--minority_negatives",
        "--minority-negatives",
        dest="minority_negatives",
        type=int,
        default=600,
        help="Synthetic minority negatives.",
    )
    parser.add_argument("--timeout", type=int, default=300, help="HTTP request timeout in seconds.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


if __name__ == "__main__":
    asyncio.run(build_dataset(parse_args()))
