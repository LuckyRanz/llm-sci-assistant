#!/usr/bin/env python3
"""Zero-shot API baseline evaluator on the exact ACL SciERC 974-sample test set.

Evaluates any OpenAI-compatible API model (e.g., Qwen2.5-32B-Instruct, qwen-plus,
deepseek-chat) using the EXACT same metric definitions as eval_model.py / eval_vllm_fp8.py,
while additionally reporting fence-stripped (Relaxed) JSON metrics and per-class F1
for fair, leak-free scientific comparison against our fine-tuned 7B model.

Zero third-party dependencies (Python 3.9+ stdlib only) — runs on Windows/macOS/Linux
with NO GPU required after shutting down AutoDL.

Example (PowerShell — Aliyun Bailian Qwen2.5-32B-Instruct):
    $env:SCI_API_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
    $env:SCI_API_KEY = "sk-your-key"
    python scripts/eval_api_baseline.py --model qwen2.5-32b-instruct --test_file data/scierc_test.json --limit 20
    python scripts/eval_api_baseline.py --model qwen2.5-32b-instruct --test_file data/scierc_test.json

Example (PowerShell — DeepSeek):
    $env:SCI_API_URL = "https://api.deepseek.com/v1/chat/completions"
    $env:SCI_API_KEY = "sk-your-key"
    python scripts/eval_api_baseline.py --model deepseek-chat --test_file data/scierc_test.json
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

LABELS = [
    "USED-FOR",
    "COMPARE",
    "PART-OF",
    "HYPONYM-OF",
    "FEATURE-OF",
    "CONJUNCTION",
    "EVALUATE-FOR",
]

DEFAULT_API_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE | re.DOTALL)


def normalize_api_url(url: str) -> str:
    url = url.strip().rstrip("/")
    if not url.endswith("/chat/completions"):
        if url.endswith("/v1"):
            url += "/chat/completions"
        else:
            url += "/v1/chat/completions"
    return url


def extract_json_object(raw: str, relaxed: bool = False) -> Optional[Dict[str, Any]]:
    s = raw.strip()
    if relaxed:
        s = FENCE_RE.sub("", s).strip()
        if not s.startswith("{"):
            m = re.search(r"\{[^{}]*\}", s, re.DOTALL)
            if m:
                s = m.group(0).strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict) and {"head", "tail", "relation"}.issubset(obj.keys()):
            return obj
    except Exception:
        return None
    return None


def compute_f1_breakdown(
    y_true: List[str], y_pred: List[str]
) -> Tuple[float, Dict[str, Tuple[float, float, float, int]]]:
    breakdown: Dict[str, Tuple[float, float, float, int]] = {}
    f1s: List[float] = []
    for lbl in LABELS:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p == lbl)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lbl and p == lbl)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p != lbl)
        support = tp + fn
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        breakdown[lbl] = (prec, rec, f1, support)
        f1s.append(f1)
    return sum(f1s) / len(f1s), breakdown


def call_chat_api(
    api_url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_input: str,
    max_tokens: int,
    timeout_s: float,
    max_retries: int,
    extra_body: Optional[Dict[str, Any]] = None,
) -> Tuple[str, int, int, Optional[str]]:
    payload: Dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_input},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }
    if extra_body:
        payload.update(extra_body)

    data_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    if api_key and api_key != "EMPTY":
        headers["Authorization"] = f"Bearer {api_key}"

    last_err: Optional[str] = None
    for attempt in range(max_retries):
        req = urllib.request.Request(api_url, data=data_bytes, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            choices = body.get("choices") or []
            if not choices:
                raise RuntimeError(f"Empty choices in response: {body}")
            msg = choices[0].get("message") or {}
            content = (msg.get("content") or "").strip()
            usage = body.get("usage") or {}
            p_tok = int(usage.get("prompt_tokens") or 0)
            c_tok = int(usage.get("completion_tokens") or 0)
            return content, p_tok, c_tok, None
        except urllib.error.HTTPError as e:
            err_body = ""
            try:
                err_body = e.read().decode("utf-8", errors="ignore")[:300]
            except Exception:
                pass
            last_err = f"HTTP {e.code}: {err_body}"
            if e.code in (401, 403, 404):
                break
            if e.code == 400 and "enable_thinking" not in err_body:
                break
            sleep_s = min(20.0, (1.8 ** attempt) * (2.0 if e.code == 429 else 1.0))
            time.sleep(sleep_s)
        except Exception as e:
            last_err = str(e)
            time.sleep(min(15.0, 1.5 ** attempt))

    return "", 0, 0, last_err or "unknown error"


def score_records(records: List[Dict[str, Any]], relaxed: bool = False) -> Dict[str, Any]:
    n = len(records)
    json_ok = 0
    ent_ok = 0
    e2e_ok = 0
    y_true: List[str] = []
    y_pred: List[str] = []
    for rec in records:
        gold = rec["gold"]
        y_true.append(gold["relation"])
        parsed = extract_json_object(rec.get("pred_raw", ""), relaxed=relaxed)
        if parsed is not None:
            json_ok += 1
            rel = str(parsed.get("relation", "")).strip().upper()
            e_match = parsed.get("head") == gold["head"] and parsed.get("tail") == gold["tail"]
            if e_match:
                ent_ok += 1
            if e_match and rel == gold["relation"]:
                e2e_ok += 1
            y_pred.append(rel)
        else:
            y_pred.append("INVALID")

    acc = sum(1 for t, p in zip(y_true, y_pred) if t == p) / n if n else 0.0
    macro_f1, breakdown = compute_f1_breakdown(y_true, y_pred)
    return {
        "n": n,
        "json_rate": json_ok / n * 100.0 if n else 0.0,
        "entity_exact": ent_ok / n * 100.0 if n else 0.0,
        "acc": acc * 100.0,
        "macro_f1": macro_f1 * 100.0,
        "e2e": e2e_ok / n * 100.0 if n else 0.0,
        "breakdown": breakdown,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate OpenAI-compatible API LLM on ACL SciERC test set (supports resume)."
    )
    parser.add_argument(
        "--api_url",
        default=os.getenv("SCI_API_URL", DEFAULT_API_URL),
        help="OpenAI-compatible chat completions URL (or set SCI_API_URL).",
    )
    parser.add_argument(
        "--api_key",
        default=os.getenv("SCI_API_KEY", ""),
        help="API key (or set SCI_API_KEY). Use EMPTY for local vLLM/llama-server.",
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Model name, e.g. qwen2.5-32b-instruct, qwen-plus, deepseek-chat.",
    )
    parser.add_argument(
        "--test_file",
        default="data/scierc_test.json",
        help="Path to scierc_test.json (974 items).",
    )
    parser.add_argument(
        "--out_file",
        default="",
        help="JSONL output path (auto-named under results/ if omitted; supports resume).",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=8,
        help="Parallel API worker threads (reduce to 3~4 if hitting HTTP 429).",
    )
    parser.add_argument("--max_tokens", type=int, default=96)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--max_retries", type=int, default=4)
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Evaluate only the first N samples (e.g. --limit 20 for quick smoke test).",
    )
    parser.add_argument(
        "--disable_thinking",
        action="store_true",
        help="Pass enable_thinking=false (useful for Qwen3 hybrid-thinking APIs).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Ignore existing output file instead of resuming.",
    )
    args = parser.parse_args()

    api_url = normalize_api_url(args.api_url)
    args.api_key = args.api_key.strip().strip('"').strip("'")
    args.model = args.model.strip()
    if args.api_key and not args.api_key.isascii():
        print(
            "[ERROR] API Key 包含中文或非 ASCII 字符，请替换为你真实的 sk-... 密钥后再运行！",
            file=sys.stderr,
        )
        sys.exit(1)
    if not args.api_key and "127.0.0.1" not in api_url and "localhost" not in api_url:
        print(
            "[ERROR] 未检测到 API Key！请先设置环境变量 $env:SCI_API_KEY=\"sk-...\" 或传 --api_key",
            file=sys.stderr,
        )
        sys.exit(1)

    test_path = Path(args.test_file)
    if not test_path.exists():
        print(
            f"[ERROR] 找不到测试集文件: {test_path.resolve()}\n"
            "请先从 AutoDL 或你的 GitHub 仓库把 data/scierc_test.json 放到该路径。",
            file=sys.stderr,
        )
        sys.exit(1)

    test_data = json.loads(test_path.read_text(encoding="utf-8"))
    if args.limit and args.limit > 0:
        test_data = test_data[: args.limit]

    safe_model = re.sub(r"[^a-zA-Z0-9._-]+", "_", args.model).strip("_")
    suffix = f"_first{args.limit}" if args.limit > 0 else ""
    out_path = Path(args.out_file) if args.out_file else Path("results") / f"pred_api_{safe_model}{suffix}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    done_map: Dict[int, Dict[str, Any]] = {}
    if out_path.exists() and not args.overwrite:
        for line in out_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                idx = int(rec["idx"])
                if not rec.get("error"):
                    done_map[idx] = rec
            except Exception:
                pass
        if done_map:
            print(f"[Resume] 检测到已完成 {len(done_map)}/{len(test_data)} 条，将仅补跑剩余样本。")

    todo_indices = [i for i in range(len(test_data)) if i not in done_map]
    extra_body = {"enable_thinking": False} if args.disable_thinking else None

    print(f"Model      : {args.model}")
    print(f"Endpoint   : {api_url}")
    print(f"Test set   : {test_path} ({len(test_data)} 条, 待跑 {len(todo_indices)} 条)")
    print(f"Concurrency: {args.concurrency} | Output: {out_path}")

    lock = threading.Lock()
    completed = len(done_map)
    err_count = 0
    t0 = time.perf_counter()

    def worker(idx: int) -> Dict[str, Any]:
        item = test_data[idx]
        gold = json.loads(item["output"])
        raw, p_tok, c_tok, err = call_chat_api(
            api_url=api_url,
            api_key=args.api_key or "EMPTY",
            model=args.model,
            system_prompt=item["instruction"],
            user_input=item["input"],
            max_tokens=args.max_tokens,
            timeout_s=args.timeout,
            max_retries=args.max_retries,
            extra_body=extra_body,
        )
        strict_obj = extract_json_object(raw, relaxed=False)
        is_strict = strict_obj is not None
        ent_ok = bool(
            is_strict
            and strict_obj.get("head") == gold["head"]
            and strict_obj.get("tail") == gold["tail"]
        )
        pred_rel = str(strict_obj.get("relation", "")).strip().upper() if is_strict else "INVALID"
        return {
            "idx": idx,
            "input": item["input"],
            "gold": gold,
            "pred_raw": raw,
            "strict_json": is_strict,
            "entity_exact": ent_ok,
            "correct": bool(is_strict and ent_ok and pred_rel == gold["relation"]),
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "error": err,
        }

    mode = "w" if args.overwrite or not out_path.exists() else "a"
    if todo_indices:
        with out_path.open(mode, encoding="utf-8") as fout:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as ex:
                futures = [ex.submit(worker, i) for i in todo_indices]
                for fut in concurrent.futures.as_completed(futures):
                    rec = fut.result()
                    with lock:
                        done_map[rec["idx"]] = rec
                        completed += 1
                        if rec.get("error"):
                            err_count += 1
                        else:
                            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            fout.flush()
                        if completed % 25 == 0 or completed == len(test_data):
                            elapsed = time.perf_counter() - t0
                            rate = (completed - (len(test_data) - len(todo_indices))) / max(elapsed, 1e-6)
                            print(
                                f"  进度: {completed}/{len(test_data)} | "
                                f"失败: {err_count} | 速度: {rate:.1f} req/s | 用时: {elapsed:.1f}s"
                            )

    total_elapsed = time.perf_counter() - t0
    ordered = [done_map[i] for i in range(len(test_data)) if i in done_map]
    # Rewrite clean ordered JSONL when all succeeded
    if len(ordered) == len(test_data) and err_count == 0:
        with out_path.open("w", encoding="utf-8") as fout:
            for rec in ordered:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

    total_p = sum(int(r.get("prompt_tokens") or 0) for r in ordered)
    total_c = sum(int(r.get("completion_tokens") or 0) for r in ordered)
    strict = score_records(ordered, relaxed=False)
    relaxed = score_records(ordered, relaxed=True)

    print(f"\n================ API Zero-Shot 评测结果: {args.model} ================")
    print(f"样本总数: {len(ordered)} (API失败: {err_count}) | 本次耗时: {total_elapsed:.1f}s")
    print(f"Token 消耗: prompt={total_p:,} | completion={total_c:,} | total={total_p + total_c:,}")
    print("\n[1] 严格口径 Strict（与 eval_model.py / eval_vllm_fp8.py 完全一致）:")
    print(
        f"  Strict JSON: {strict['json_rate']:.2f}% | Entity Exact: {strict['entity_exact']:.2f}% | "
        f"Acc: {strict['acc']:.2f}% | Macro-F1: {strict['macro_f1']:.2f}% | Strict E2E: {strict['e2e']:.2f}%"
    )
    print("\n[2] 宽松口径 Relaxed（自动剥离 ```json 代码块，排除格式扣分因素）:")
    print(
        f"  Parsed JSON: {relaxed['json_rate']:.2f}% | Entity Exact: {relaxed['entity_exact']:.2f}% | "
        f"Acc: {relaxed['acc']:.2f}% | Macro-F1: {relaxed['macro_f1']:.2f}% | E2E: {relaxed['e2e']:.2f}%"
    )
    print("\n[3] 7 类科研关系逐类 F1（Strict）:")
    print(f"  {'Relation':<14} {'Prec':>7} {'Rec':>7} {'F1':>7} {'Support':>8}")
    for lbl in LABELS:
        pr, rc, f1, sup = strict["breakdown"][lbl]
        print(f"  {lbl:<14} {pr*100:6.2f}% {rc*100:6.2f}% {f1*100:6.2f}% {sup:8d}")
    print("========================================================================")

    if err_count > 0:
        sample_errs = [r["error"] for r in ordered if r.get("error")][:3]
        print(f"\n[WARN] 有 {err_count} 条请求失败，可直接重跑同一命令自动断点续跑。示例报错: {sample_errs}")


if __name__ == "__main__":
    main()
