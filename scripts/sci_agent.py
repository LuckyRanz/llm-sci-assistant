import json
import os
import time
from typing import TypedDict, List, Dict, Any
import requests
from rank_bm25 import BM25Okapi
from langgraph.graph import StateGraph, END

# 默认走本地 vLLM FP8；无卡时通过环境变量无缝切云端 API
VLLM_URL = os.getenv("SCI_API_URL", "http://127.0.0.1:8000/v1/chat/completions")
API_KEY = os.getenv("SCI_API_KEY", "EMPTY")
MODEL_NAME = os.getenv("SCI_MODEL_NAME", "/root/autodl-tmp/models/Qwen2.5-7B-SciERC-Merged")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORPUS_PATH = os.path.join(BASE_DIR, "data", "scierc_test.json")
VALID_RELS = {"USED-FOR", "COMPARE", "PART-OF", "HYPONYM-OF", "FEATURE-OF", "CONJUNCTION", "EVALUATE-FOR"}

with open(CORPUS_PATH, "r", encoding="utf-8") as f:
    CORPUS = json.load(f)
BM25 = BM25Okapi([x["input"].lower().split() for x in CORPUS])

class AgentState(TypedDict):
    query: str
    retrieved_docs: List[Dict[str, Any]]
    raw_extractions: List[Dict[str, Any]]
    verified_triples: List[Dict[str, Any]]
    errors: List[str]
    retry_count: int
    trajectory: List[str]

def retrieve_node(state: AgentState) -> AgentState:
    t0 = time.perf_counter()
    scores = BM25.get_scores(state["query"].lower().split())
    top_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:3]
    docs = [CORPUS[i] for i in top_idx]
    ms = (time.perf_counter() - t0) * 1000
    return {
        **state,
        "retrieved_docs": docs,
        "trajectory": state["trajectory"] + [f"[Retrieve] BM25 召回 Top-{len(docs)} 相关论文句 ({ms:.1f} ms)"],
    }

def extract_node(state: AgentState) -> AgentState:
    t0 = time.perf_counter()
    headers = {"Authorization": f"Bearer {API_KEY}"} if API_KEY != "EMPTY" else {}
    outputs = []
    for doc in state["retrieved_docs"]:
        sys_prompt = doc["instruction"]
        if state["errors"]:
            sys_prompt += f" Previous validation errors to fix: {'; '.join(state['errors'])}"
        resp = requests.post(
            VLLM_URL,
            headers=headers,
            json={
                "model": MODEL_NAME,
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": doc["input"]},
                ],
                "max_tokens": 96,
                "temperature": 0.0,
            },
            timeout=60,
        ).json()
        raw = resp["choices"][0]["message"]["content"].strip()
        outputs.append({"sentence": doc["input"], "raw": raw})
    ms = (time.perf_counter() - t0) * 1000
    engine_tag = "vLLM FP8" if API_KEY == "EMPTY" else MODEL_NAME
    return {
        **state,
        "raw_extractions": outputs,
        "trajectory": state["trajectory"] + [f"[Extract] 调用 {engine_tag} 完成 {len(outputs)} 条抽取 ({ms:.1f} ms)"],
    }

def verify_node(state: AgentState) -> AgentState:
    verified, errs = [], []
    for idx, item in enumerate(state["raw_extractions"]):
        try:
            obj = json.loads(item["raw"])
            head, tail, rel = obj["head"], obj["tail"], str(obj["relation"]).upper()
            if rel not in VALID_RELS:
                errs.append(f"Doc#{idx} 非法关系类别: {rel}")
            elif head not in item["sentence"] or tail not in item["sentence"]:
                errs.append(f"Doc#{idx} 检测到实体幻觉: ({head}, {tail})")
            else:
                verified.append({"head": head, "relation": rel, "tail": tail})
        except Exception as e:
            errs.append(f"Doc#{idx} JSON解析失败: {e}")

    status = "全部通过防幻觉校验" if not errs else f"发现 {len(errs)} 处异常，触发重试"
    return {
        **state,
        "verified_triples": verified,
        "errors": errs,
        "retry_count": state["retry_count"] + (1 if errs else 0),
        "trajectory": state["trajectory"] + [f"[Verify] 自检完成: {status} (通过 {len(verified)}/{len(state['raw_extractions'])})"],
    }

def should_retry(state: AgentState) -> str:
    return "extract" if (state["errors"] and state["retry_count"] < 2) else "report"

def report_node(state: AgentState) -> AgentState:
    return {**state, "trajectory": state["trajectory"] + ["[Report] 生成结构化科研知识三元组报告"]}

builder = StateGraph(AgentState)
builder.add_node("retrieve", retrieve_node)
builder.add_node("extract", extract_node)
builder.add_node("verify", verify_node)
builder.add_node("report", report_node)
builder.set_entry_point("retrieve")
builder.add_edge("retrieve", "extract")
builder.add_edge("extract", "verify")
builder.add_conditional_edges("verify", should_retry, {"extract": "extract", "report": "report"})
builder.add_edge("report", END)
agent = builder.compile()
