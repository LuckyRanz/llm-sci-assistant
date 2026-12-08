import asyncio, json, time, aiohttp

MODEL_PATH = "/root/autodl-tmp/models/Qwen2.5-7B-SciERC-Merged"
TEST_FILE = "/root/autodl-tmp/llm-sci-assistant/data/scierc_test.json"
LABELS = ["USED-FOR", "COMPARE", "PART-OF", "HYPONYM-OF", "FEATURE-OF", "CONJUNCTION", "EVALUATE-FOR"]

async def call_one(session, sem, item):
    payload = {
        "model": MODEL_PATH,
        "messages": [
            {"role": "system", "content": item["instruction"]},
            {"role": "user", "content": item["input"]},
        ],
        "max_tokens": 96,
        "temperature": 0.0,
    }
    async with sem:
        async with session.post("http://127.0.0.1:8000/v1/chat/completions", json=payload) as r:
            res = await r.json()
            return res["choices"][0]["message"]["content"].strip()

async def main():
    data = json.load(open(TEST_FILE, encoding="utf-8"))
    sem = asyncio.Semaphore(32)
    t0 = time.perf_counter()
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=300)) as session:
        preds = await asyncio.gather(*[call_one(session, sem, x) for x in data])
    elapsed = time.perf_counter() - t0

    n = len(data)
    strict_json, entity_exact, e2e_ok = 0, 0, 0
    yt, yp = [], []
    for item, raw in zip(data, preds):
        gold = json.loads(item["output"])
        yt.append(gold["relation"])
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict) and {"head", "tail", "relation"}.issubset(obj.keys()):
                strict_json += 1
                rel = str(obj["relation"]).strip().upper()
                ent_ok = (obj["head"] == gold["head"] and obj["tail"] == gold["tail"])
                if ent_ok: entity_exact += 1
                if ent_ok and rel == gold["relation"]: e2e_ok += 1
                yp.append(rel)
                continue
        except Exception:
            pass
        yp.append("INVALID")

    f1s = []
    for lbl in LABELS:
        tp = sum(1 for t, p in zip(yt, yp) if t == lbl and p == lbl)
        fp = sum(1 for t, p in zip(yt, yp) if t != lbl and p == lbl)
        fn = sum(1 for t, p in zip(yt, yp) if t == lbl and p != lbl)
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)

    print(f"\n====== vLLM FP8 量化精度评测 (974条, 耗时 {elapsed:.1f}s) ======")
    print(f"Strict JSON: {strict_json/n*100:.2f}% | Entity Exact: {entity_exact/n*100:.2f}%")
    print(f"Acc: {sum(t==p for t,p in zip(yt,yp))/n*100:.2f}% | Macro-F1: {sum(f1s)/len(f1s)*100:.2f}% | Strict E2E: {e2e_ok/n*100:.2f}%")

asyncio.run(main())
