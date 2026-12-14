"""SciGraph LangGraph Reflection Agent & Dual-Engine Extraction Core.

Features:
- Dual-engine OpenAI-compatible inference: local vLLM FP8 (RTX 4090) OR cloud APIs
  (DashScope Qwen / DeepSeek / custom OpenAI-compatible endpoint), plus automatic
  offline Demo Replay fallback when no GPU / API key is configured.
- 4-node directed state machine: Retrieve -> Extract -> Verify -(retry)-> Report.
  Uses native `langgraph.graph.StateGraph` when installed, with a lightweight
  equivalent fallback runner for zero-dependency local preview.
- Selective Reflection Retry: when Verify flags JSON schema errors, invalid relation
  enums, or entity span hallucinations, ONLY failed documents are routed back to
  Extract with structured per-document error feedback.
- Auto-loads full ACL SciERC test set (`data/scierc_test.json`, 974 rows) when
  present, alongside the curated connected `data/demo_corpus.json` (30 rows).
"""

from __future__ import annotations

import json
import math
import os
import re
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, TypedDict
from urllib.parse import urlparse

import requests

try:
    from .benchmarks import RELATION_MAP, SYSTEM_PROMPT, VALID_RELS
except ImportError:  # pragma: no cover - direct script execution
    from benchmarks import RELATION_MAP, SYSTEM_PROMPT, VALID_RELS

try:
    from rank_bm25 import BM25Okapi as _BM25Impl

    HAS_RANK_BM25 = True
except ImportError:
    _BM25Impl = None
    HAS_RANK_BM25 = False

try:
    from langgraph.graph import END as _LG_END
    from langgraph.graph import StateGraph as _LG_StateGraph

    HAS_LANGGRAPH = True
except ImportError:
    _LG_END = "__END__"
    _LG_StateGraph = None
    HAS_LANGGRAPH = False

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DEFAULT_VLLM_URL = "http://127.0.0.1:8000/v1/chat/completions"
DEFAULT_VLLM_MODEL = "/root/autodl-tmp/models/Qwen2.5-7B-SciERC-Merged"

# Optional lightweight .env loader (avoids forcing python-dotenv)
def _load_dotenv(env_path: Path) -> None:
    if not env_path.is_file():
        return
    try:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val
    except OSError:
        pass


_load_dotenv(BASE_DIR / ".env")

# Lightweight bilingual query expansion for Chinese academic search inputs
ZH_EN_EXPANSION: Dict[str, str] = {
    "目标跟踪": "visual object tracking tracker",
    "视觉跟踪": "visual object tracking",
    "粒子滤波": "particle-filter tracker",
    "卡尔曼": "Kalman filter prediction techniques",
    "机器翻译": "machine translation systems neural",
    "翻译": "translation process machine translation",
    "评测": "evaluation techniques metric BLEU",
    "指标": "metric evaluation BLEU mIoU SAM",
    "语音识别": "speech recognition acoustic model",
    "声学": "acoustic model speech sound quality",
    "语言模型": "language model",
    "语音质量": "sound quality electrolaryngeal speech",
    "语义分割": "semantic segmentation feature pyramid",
    "图像分割": "semantic segmentation convolutional",
    "特征提取": "feature pyramid spatial pooling",
    "高光谱": "hyperspectral image compression MWC-Net",
    "小波": "multi-scale wavelet transform",
    "注意力": "attention self-attention spatial-spectral",
    "风速": "wind speed prediction TVF-EMD",
    "模态分解": "TVF-EMD decomposition wind speed",
    "逃逸算法": "improved escape algorithm TVF-EMD",
    "对比": "outperforms better than compare",
}


class SimpleBM25:
    """Standard Okapi BM25 fallback (k1=1.5, b=0.75) when rank-bm25 is absent."""

    def __init__(self, corpus: List[List[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.corpus_size = len(corpus)
        self.doc_len = [len(doc) for doc in corpus]
        self.avgdl = sum(self.doc_len) / max(self.corpus_size, 1)
        self.doc_freqs: List[Counter] = []
        df: Counter = Counter()
        for doc in corpus:
            counts = Counter(doc)
            self.doc_freqs.append(counts)
            for token in counts:
                df[token] += 1
        self.idf: Dict[str, float] = {
            token: math.log((self.corpus_size - freq + 0.5) / (freq + 0.5) + 1.0)
            for token, freq in df.items()
        }

    def get_scores(self, query_tokens: List[str]) -> List[float]:
        scores = [0.0] * self.corpus_size
        if not query_tokens or self.corpus_size == 0:
            return scores
        for i, counts in enumerate(self.doc_freqs):
            dl = self.doc_len[i]
            denom_base = self.k1 * (1.0 - self.b + self.b * dl / max(self.avgdl, 1e-9))
            score = 0.0
            for tok in query_tokens:
                tf = counts.get(tok, 0)
                if tf > 0 and tok in self.idf:
                    score += self.idf[tok] * (tf * (self.k1 + 1.0)) / (tf + denom_base)
            scores[i] = score
        return scores


def _tokenize(text: str) -> List[str]:
    cleaned = re.sub(r"\[\[|\]\]|<<|>>", " ", text.lower())
    return re.findall(r"[a-z0-9][a-z0-9\-+\.]*", cleaned)


def expand_query_bilingual(query: str) -> Tuple[str, List[str]]:
    """Expand Chinese academic terms into English tokens for BM25 retrieval."""
    additions: List[str] = []
    for zh, en in ZH_EN_EXPANSION.items():
        if zh in query:
            additions.append(en)
    if not additions:
        return query, []
    return f"{query} {' '.join(additions)}", additions


def strip_sentence_prefix(raw_input: str) -> str:
    text = raw_input.strip()
    if text.lower().startswith("sentence:"):
        text = text[len("sentence:") :].strip()
    return text


def parse_marked_sentence(raw_sentence: str) -> Dict[str, Any]:
    """Extract [[head]] and <<tail>> markers and compute clean offsets."""
    s = strip_sentence_prefix(raw_sentence)
    head_text = ""
    tail_text = ""

    # Walk tokens sequentially so character offsets in clean text are exact
    pattern = re.compile(r"\[\[\s*(.*?)\s*\]\]|<<\s*(.*?)\s*>>")
    clean_parts: List[str] = []
    cursor = 0
    head_span: Optional[Tuple[int, int]] = None
    tail_span: Optional[Tuple[int, int]] = None
    clean_len = 0

    for m in pattern.finditer(s):
        prefix = s[cursor : m.start()]
        clean_parts.append(prefix)
        clean_len += len(prefix)
        if m.group(1) is not None:
            ent = m.group(1).strip()
            head_text = ent
            head_span = (clean_len, clean_len + len(ent))
            clean_parts.append(ent)
            clean_len += len(ent)
        else:
            ent = m.group(2).strip()
            tail_text = ent
            tail_span = (clean_len, clean_len + len(ent))
            clean_parts.append(ent)
            clean_len += len(ent)
        cursor = m.end()

    clean_parts.append(s[cursor:])
    clean_text = "".join(clean_parts)

    return {
        "marked": s,
        "clean": clean_text,
        "marked_head": head_text,
        "marked_tail": tail_text,
        "head_span": list(head_span) if head_span else None,
        "tail_span": list(tail_span) if tail_span else None,
        "has_markers": bool(head_text and tail_text),
    }


def inject_entity_markers(plain: str, head: str, tail: str) -> Tuple[Optional[str], Optional[str]]:
    """Safely wrap verbatim head and tail spans in [[ ... ]] and << ... >>."""
    text = strip_sentence_prefix(plain)
    h = head.strip()
    t = tail.strip()
    if not h or not t:
        return None, "请先同时指定头实体 (Head) 与尾实体 (Tail)。"
    if h == t:
        return None, "头实体与尾实体不能完全相同。"

    h_pos = text.find(h)
    t_pos = text.find(t)
    if h_pos < 0:
        return None, f"原文中未精确找到头实体：{h!r}"
    if t_pos < 0:
        return None, f"原文中未精确找到尾实体：{t!r}"

    # Handle overlapping spans cleanly
    if not (h_pos + len(h) <= t_pos or t_pos + len(t) <= h_pos):
        # Try finding another occurrence of tail after head (or head after tail)
        alt_t = text.find(t, h_pos + len(h))
        alt_h = text.find(h, t_pos + len(t))
        if alt_t >= 0:
            t_pos = alt_t
        elif alt_h >= 0:
            h_pos = alt_h
        else:
            return None, "头实体与尾实体在原文中位置重叠，请重新划词选择。"

    spans = sorted(
        [(h_pos, h_pos + len(h), "head", h), (t_pos, t_pos + len(t), "tail", t)],
        key=lambda x: x[0],
        reverse=True,
    )
    marked = text
    for start, end, kind, ent in spans:
        wrapped = f"[[ {ent} ]]" if kind == "head" else f"<< {ent} >>"
        marked = marked[:start] + wrapped + marked[end:]
    return marked, None


def _heuristic_demo_relation(clean_sentence: str, head: str, tail: str) -> str:
    """Transparent pattern-based classifier strictly for offline Demo mode."""
    low = clean_sentence.lower()
    if any(k in low for k in ("outperform", "better than", "superior to", "compared with", "compared to", "versus", " vs ")):
        return "COMPARE"
    if any(k in low for k in ("evaluate", "benchmark", "quantify", "bleu", "miou", "word error rate", "spectral angle mapper", "psnr", "primary metric", "measure")):
        # Check if head itself looks like a metric/evaluation technique
        hl = head.lower()
        if any(m in hl for m in ("metric", "score", "bleu", "miou", "sam", "psnr", "rmse", "mae", "error", "accuracy", "f1", "evaluation")):
            if "such as" in low or "one of the" in low or "representative of" in low:
                return "HYPONYM-OF"
            return "EVALUATE-FOR"
    if any(k in low for k in ("such as", "is a type of", "representative of", "one of the widely used", "subclass of", "kind of")):
        return "HYPONYM-OF"
    if any(k in low for k in ("integrated into", "component of", "building block of", "embedded inside", "part of", "consists of", "module in", "layer is a")):
        return "PART-OF"
    if any(k in low for k in ("quality of", "property of", "feature of", "characteristic of", "attribute of", "sharpness")):
        return "FEATURE-OF"
    between_pat = re.escape(head.lower()) + r"\s*(?:and|or|as well as|,)\s*(?:a\s+|an\s+|the\s+|neural\s+)?" + re.escape(tail.lower())
    if re.search(between_pat, low):
        return "CONJUNCTION"
    return "USED-FOR"


def verify_extraction(raw_output: str, marked_sentence: str) -> Dict[str, Any]:
    """Run deterministic 3-gate anti-hallucination audit on a single raw model output."""
    parsed_sent = parse_marked_sentence(marked_sentence)
    clean_sent = parsed_sent["clean"]
    raw_stripped = (raw_output or "").strip()

    has_code_fence = raw_stripped.startswith("```")
    obj: Optional[Dict[str, Any]] = None
    json_ok = False
    json_msg = ""

    if has_code_fence:
        json_msg = "输出多带了多余的代码框符号 (```)，不符合纯数据格式要求"
    else:
        try:
            candidate = json.loads(raw_stripped)
            if isinstance(candidate, dict) and {"head", "tail", "relation"}.issubset(candidate.keys()):
                if all(isinstance(candidate[k], str) and candidate[k].strip() for k in ("head", "tail", "relation")):
                    obj = {
                        "head": candidate["head"].strip(),
                        "tail": candidate["tail"].strip(),
                        "relation": candidate["relation"].strip().upper(),
                    }
                    json_ok = True
                    json_msg = "通过 · 输出格式整齐（标准 JSON，程序可直接画图）"
                else:
                    json_msg = "输出字段里有空值或格式不对"
            else:
                json_msg = "缺少必需字段（起点词 head / 终点词 tail / 关系 relation）"
        except Exception as exc:
            json_msg = f"格式无法解析（不是标准 JSON）: {exc}"

    rel_ok = False
    rel_msg = "跳过（先需通过格式检查）"
    ent_ok = False
    ent_msg = "跳过（先需通过格式检查）"
    head_offset: Optional[List[int]] = None
    tail_offset: Optional[List[int]] = None
    issues: List[str] = []

    if not json_ok:
        issues.append(json_msg)
    else:
        assert obj is not None
        rel = obj["relation"]
        if rel in VALID_RELS:
            rel_ok = True
            rel_zh = RELATION_MAP[rel].get("zh_full", RELATION_MAP[rel]["zh"])
            rel_msg = f"通过 · 属于规定的 7 种学术关系（{rel_zh} / {rel}）"
        else:
            rel_msg = f"关系不在规定范围内：{rel!r}（只允许 7 种标准学术关系）"
            issues.append(rel_msg)

        head, tail = obj["head"], obj["tail"]
        h_idx = clean_sent.find(head)
        t_idx = clean_sent.find(tail)
        if h_idx >= 0:
            head_offset = [h_idx, h_idx + len(head)]
        if t_idx >= 0:
            tail_offset = [t_idx, t_idx + len(tail)]

        expected_h = parsed_sent["marked_head"]
        expected_t = parsed_sent["marked_tail"]
        ent_errs: List[str] = []
        if h_idx < 0:
            ent_errs.append(f"起点词 {head!r} 在论文原句里找不到（AI 偷偷改词或编造了）")
        elif expected_h and head != expected_h:
            ent_errs.append(f"起点词 {head!r} 与指定的 {expected_h!r} 不一致")

        if t_idx < 0:
            ent_errs.append(f"终点词 {tail!r} 在论文原句里找不到（AI 偷偷改词或编造了）")
        elif expected_t and tail != expected_t:
            ent_errs.append(f"终点词 {tail!r} 与指定的 {expected_t!r} 不一致")

        if not ent_errs:
            ent_ok = True
            ent_msg = f"通过 · 与原文一字不差（起点位置 {head_offset}，终点位置 {tail_offset}）"
        else:
            ent_msg = "；".join(ent_errs)
            issues.extend(ent_errs)

    passed = json_ok and rel_ok and ent_ok
    return {
        "passed": passed,
        "triple": obj if passed else None,
        "parsed": obj,
        "raw": raw_stripped,
        "checks": {
            "json_schema": {"ok": json_ok, "label": "第 1 关 · 格式规范检查 (JSON)", "detail": json_msg},
            "relation_enum": {"ok": rel_ok, "label": "第 2 关 · 关系类别检查 (7 类范围)", "detail": rel_msg},
            "entity_grounding": {"ok": ent_ok, "label": "第 3 关 · 原文一致检查 (防编造/改词)", "detail": ent_msg},
        },
        "head_offset": head_offset,
        "tail_offset": tail_offset,
        "issues": issues,
    }


class CorpusStore:
    """Manages demo & full SciERC corpora with cached BM25 indices."""

    def __init__(self) -> None:
        self.corpora: Dict[str, List[Dict[str, Any]]] = {}
        self.indices: Dict[str, Any] = {}
        self.gold_lookup: Dict[str, Dict[str, str]] = {}
        self._load_all()

    def _build_bm25(self, docs: List[Dict[str, Any]]) -> Any:
        tokenized = [_tokenize(d.get("input", "")) for d in docs]
        if HAS_RANK_BM25 and _BM25Impl is not None:
            return _BM25Impl(tokenized)
        return SimpleBM25(tokenized)

    def _index_gold(self, docs: List[Dict[str, Any]]) -> None:
        for d in docs:
            out_raw = d.get("output")
            if not out_raw:
                continue
            try:
                out_obj = json.loads(out_raw) if isinstance(out_raw, str) else out_raw
            except Exception:
                continue
            key = parse_marked_sentence(d.get("input", ""))["marked"]
            if key and isinstance(out_obj, dict):
                self.gold_lookup[key] = out_obj

    def _load_file(self, name: str, path: Path) -> None:
        if not path.is_file():
            return
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, list) and raw:
                self.corpora[name] = raw
                self.indices[name] = self._build_bm25(raw)
                self._index_gold(raw)
        except Exception:
            pass

    def _load_all(self) -> None:
        custom_path = os.getenv("SCI_CORPUS_PATH", "").strip()
        if custom_path:
            self._load_file("full", Path(custom_path))
        full_default = DATA_DIR / "scierc_test.json"
        if "full" not in self.corpora and full_default.is_file():
            self._load_file("full", full_default)
        demo_path = DATA_DIR / "demo_corpus.json"
        self._load_file("demo", demo_path)

    def default_key(self) -> str:
        # Prefer demo if full isn't installed; if full IS installed, still let UI switch cleanly
        return "full" if "full" in self.corpora else "demo"

    def search(self, query: str, top_k: int = 5, corpus_key: Optional[str] = None) -> Tuple[List[Dict[str, Any]], str, List[str]]:
        key = corpus_key if corpus_key in self.corpora else self.default_key()
        docs = self.corpora.get(key, [])
        index = self.indices.get(key)
        if not docs or index is None:
            return [], key, []

        expanded, zh_hits = expand_query_bilingual(query)
        q_tokens = _tokenize(expanded)
        k = max(1, min(int(top_k), 10, len(docs)))

        if not q_tokens:
            chosen = [(i, 0.0) for i in range(k)]
        else:
            scores = list(index.get_scores(q_tokens))
            ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
            chosen = [(i, float(scores[i])) for i in ranked[:k]]

        max_score = max((s for _, s in chosen), default=0.0)
        results: List[Dict[str, Any]] = []
        for rank, (idx, raw_score) in enumerate(chosen, start=1):
            rec = docs[idx]
            parsed = parse_marked_sentence(rec.get("input", ""))
            norm = round((raw_score / max_score) * 100.0, 1) if max_score > 0 else 0.0
            results.append(
                {
                    "rank": rank,
                    "doc_id": rec.get("id", f"{key}-{idx:04d}"),
                    "topic": rec.get("topic", "ACL SciERC Test"),
                    "source": rec.get("source", "SciERC Test Set (n=974)" if key == "full" else "Curated Corpus"),
                    "instruction": rec.get("instruction", SYSTEM_PROMPT),
                    "input": rec.get("input", ""),
                    "marked": parsed["marked"],
                    "clean": parsed["clean"],
                    "head_span": parsed["head_span"],
                    "tail_span": parsed["tail_span"],
                    "marked_head": parsed["marked_head"],
                    "marked_tail": parsed["marked_tail"],
                    "gold_output": rec.get("output"),
                    "bm25_score": round(raw_score, 3),
                    "relevance_pct": norm,
                }
            )
        return results, key, zh_hits

    def info(self) -> Dict[str, Any]:
        return {
            "available": [
                {
                    "key": k,
                    "count": len(v),
                    "label": "ACL SciERC 全量测试集" if k == "full" else "精选互联演示语料（含作者论文）",
                }
                for k, v in self.corpora.items()
            ],
            "default": self.default_key(),
            "bm25_backend": "rank-bm25 (BM25Okapi)" if HAS_RANK_BM25 else "builtin Okapi BM25",
        }


def _is_real_api_key(k: str) -> bool:
    s = (k or "").strip()
    if not s or s == "EMPTY":
        return False
    low = s.lower()
    if low.startswith(("paste_", "sk-your-", "your_")):
        return False
    return True


@dataclass
class EngineConfig:
    """In-memory runtime engine settings (never persisted back to git-tracked code)."""

    mode: str = field(default_factory=lambda: os.getenv("SCI_MODE", "auto").strip().lower() or "auto")
    api_url: str = field(
        default_factory=lambda: (
            os.getenv("SCI_API_URL", "").strip()
            or ("https://api.deepseek.com/v1/chat/completions" if _is_real_api_key(os.getenv("DEEPSEEK_API_KEY", "")) else DEFAULT_VLLM_URL)
        )
    )
    api_key: str = field(
        default_factory=lambda: (
            os.getenv("SCI_API_KEY", "").strip()
            if _is_real_api_key(os.getenv("SCI_API_KEY", ""))
            else (os.getenv("DEEPSEEK_API_KEY", "").strip() or "EMPTY")
        )
    )
    model_name: str = field(
        default_factory=lambda: (
            os.getenv("SCI_MODEL_NAME", "").strip()
            or ("deepseek-chat" if _is_real_api_key(os.getenv("DEEPSEEK_API_KEY", "")) else DEFAULT_VLLM_MODEL)
        )
    )
    timeout_s: float = 45.0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)
    _last_probe_ts: float = field(default=0.0, repr=False, compare=False)
    _last_vllm_alive: bool = field(default=False, repr=False, compare=False)

    def _mask_key(self) -> str:
        k = self.api_key
        if not k or k == "EMPTY":
            return ""
        if len(k) <= 8:
            return "****"
        return f"{k[:4]}...{k[-4:]}"

    def is_local_vllm_url(self) -> bool:
        parsed = urlparse(self.api_url)
        host = (parsed.hostname or "").lower()
        return host in ("127.0.0.1", "localhost", "0.0.0.0")

    def probe_local_vllm(self, force: bool = False) -> bool:
        now = time.time()
        if not force and (now - self._last_probe_ts) < 10.0:
            return self._last_vllm_alive
        parsed = urlparse(self.api_url)
        health_url = f"{parsed.scheme or 'http'}://{parsed.netloc}/health"
        alive = False
        try:
            r = requests.get(health_url, timeout=0.6)
            alive = r.status_code == 200
        except Exception:
            alive = False
        self._last_probe_ts = now
        self._last_vllm_alive = alive
        return alive

    def resolve_active_mode(self, force_probe: bool = False) -> str:
        with self._lock:
            m = self.mode
            has_key = _is_real_api_key(self.api_key)
            local = self.is_local_vllm_url()
        if m == "demo":
            return "demo"
        if m == "vllm":
            return "vllm"
        if m in ("api", "openai_compat", "cloud"):
            return "api" if (has_key or local) else "demo"
        # Auto resolution: prefer live local vLLM / Jetson llama-server, else configured cloud API key, else demo
        if local and self.probe_local_vllm(force=force_probe):
            return "vllm"
        if has_key:
            return "api"
        return "demo"

    def status_dict(self, force_probe: bool = False) -> Dict[str, Any]:
        active = self.resolve_active_mode(force_probe=force_probe)
        with self._lock:
            has_key = _is_real_api_key(self.api_key)
            if active == "vllm":
                label = "本地高速模型已连接 (FP8)"
                short_model = Path(self.model_name).name or self.model_name
                tone = "green"
                desc = "已连接本地 RTX 4090 加速服务，实时调用专项训练后的科研模型。"
            elif active == "api":
                label = f"云端在线模型 · {self.model_name}"
                short_model = self.model_name
                tone = "blue"
                desc = "已切换至云端在线接口，普通电脑无需显卡即可实时分析。"
            else:
                label = "离线演示模式（无需显卡）"
                short_model = "离线示例回放"
                tone = "amber"
                desc = "当前未连接显卡服务且未填在线密钥，已自动开启离线演示模式（所有功能均可点击体验）。"
            return {
                "configured_mode": self.mode,
                "active_mode": active,
                "label": label,
                "tone": tone,
                "description": desc,
                "api_url": self.api_url,
                "model_name": self.model_name,
                "short_model": short_model,
                "api_key_set": has_key,
                "api_key_masked": self._mask_key(),
                "local_vllm_reachable": self._last_vllm_alive if self.is_local_vllm_url() else False,
                "graph_backend": "LangGraph StateGraph" if HAS_LANGGRAPH else "builtin StateGraph fallback",
                "bm25_backend": "rank-bm25 (BM25Okapi)" if HAS_RANK_BM25 else "builtin Okapi BM25",
            }

    def update(
        self,
        mode: Optional[str] = None,
        api_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
    ) -> Tuple[bool, str]:
        with self._lock:
            if mode is not None:
                m = mode.strip().lower()
                if m not in ("auto", "vllm", "api", "demo"):
                    return False, f"不支持的模式: {mode}"
                self.mode = m
            if api_url is not None and api_url.strip():
                u = api_url.strip()
                parsed = urlparse(u)
                if parsed.scheme not in ("http", "https") or not parsed.netloc:
                    return False, "API 地址必须是合法的 http:// 或 https:// URL。"
                self.api_url = u
            if api_key is not None:
                k = api_key.strip()
                # Preserve previous key when placeholder sent; allow explicit clear via EMPTY
                if k == "EMPTY":
                    self.api_key = "EMPTY"
                elif k and "..." not in k:
                    self.api_key = k
            if model_name is not None and model_name.strip():
                self.model_name = model_name.strip()
            self._last_probe_ts = 0.0
        return True, "配置已在内存中更新（不会写入代码文件，可放心推送 GitHub）。"


CORPUS_STORE = CorpusStore()
ENGINE_CONFIG = EngineConfig()


def _call_llm_raw(system_prompt: str, user_content: str, doc_gold: Optional[str] = None, *, max_tokens: int = 128) -> Tuple[str, str, float]:
    """Call active inference backend and return (raw_text, engine_tag, latency_ms)."""
    active = ENGINE_CONFIG.resolve_active_mode()
    t0 = time.perf_counter()

    if active == "demo":
        # Lightweight authentic replay from SciERC gold or transparent pattern rule
        parsed = parse_marked_sentence(user_content)
        gold = None
        if doc_gold:
            try:
                gold = json.loads(doc_gold) if isinstance(doc_gold, str) else doc_gold
            except Exception:
                gold = None
        if gold is None:
            gold = CORPUS_STORE.gold_lookup.get(parsed["marked"])
        if gold is not None:
            raw = json.dumps(gold, ensure_ascii=False)
        else:
            rel = _heuristic_demo_relation(parsed["clean"], parsed["marked_head"], parsed["marked_tail"])
            raw = json.dumps(
                {"head": parsed["marked_head"], "tail": parsed["marked_tail"], "relation": rel},
                ensure_ascii=False,
            )
        # Brief simulated latency isn't faked to inflate numbers; record actual compute ms
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return raw, "Demo Replay (离线)", ms

    url = ENGINE_CONFIG.api_url
    key = ENGINE_CONFIG.api_key
    model = ENGINE_CONFIG.model_name
    headers = {"Content-Type": "application/json"}
    if key and key != "EMPTY":
        headers["Authorization"] = f"Bearer {key}"

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }
    resp = requests.post(url, headers=headers, json=payload, timeout=ENGINE_CONFIG.timeout_s)
    resp.raise_for_status()
    data = resp.json()
    raw = data["choices"][0]["message"]["content"].strip()
    ms = round((time.perf_counter() - t0) * 1000.0, 1)
    tag = "vLLM FP8" if active == "vllm" else model
    return raw, tag, ms


def _build_simulated_defect(doc: Dict[str, Any]) -> str:
    """Create a realistic Base-model-style hallucination for Reflection retry demo."""
    head = doc.get("marked_head") or "entity"
    tail = doc.get("marked_tail") or "target"
    paraphrased_head = (head + "s") if not head.endswith("s") else head[:-1]
    if paraphrased_head in doc.get("clean", ""):
        paraphrased_head = f"proposed {head}"
    return json.dumps(
        {"head": paraphrased_head, "tail": tail, "relation": "RELATED-TO"},
        ensure_ascii=False,
    )


class AgentState(TypedDict):
    query: str
    top_k: int
    corpus_key: str
    simulate_retry: bool
    max_retries: int
    active_corpus: str
    zh_expansions: List[str]
    retrieved_docs: List[Dict[str, Any]]
    extractions: Dict[int, Dict[str, Any]]
    audits: Dict[int, Dict[str, Any]]
    failed_indices: List[int]
    retry_count: int
    retry_history: List[Dict[str, Any]]
    verified_triples: List[Dict[str, Any]]
    summary: Dict[str, Any]
    node_timings: Dict[str, float]
    engine_used: str
    trajectory: List[Dict[str, Any]]


def retrieve_node(state: AgentState) -> AgentState:
    t0 = time.perf_counter()
    docs, active_corpus, zh_hits = CORPUS_STORE.search(
        state["query"],
        top_k=state.get("top_k", 5),
        corpus_key=state.get("corpus_key") or None,
    )
    ms = round((time.perf_counter() - t0) * 1000.0, 2)
    extra = f"（已自动把中文词转为 {len(zh_hits)} 组英文检索词）" if zh_hits else ""
    corpus_zh = "完整测试集" if active_corpus == "full" else "精选演示库"
    step = {
        "node": "retrieve",
        "title": "第 1 步 · 查找相关论文句 (BM25)",
        "status": "ok" if docs else "warn",
        "ms": ms,
        "detail": f"从{corpus_zh}找出最相关的 {len(docs)} 句论文{extra}",
    }
    timings = dict(state.get("node_timings", {}))
    timings["retrieve"] = ms
    return {
        **state,
        "active_corpus": active_corpus,
        "zh_expansions": zh_hits,
        "retrieved_docs": docs,
        "extractions": {},
        "audits": {},
        "failed_indices": list(range(len(docs))),
        "node_timings": timings,
        "trajectory": state["trajectory"] + [step],
    }


def extract_node(state: AgentState) -> AgentState:
    t0 = time.perf_counter()
    attempt = state["retry_count"]
    docs = state["retrieved_docs"]
    target_indices = state["failed_indices"] if attempt > 0 else list(range(len(docs)))
    extractions = dict(state.get("extractions", {}))
    prev_audits = state.get("audits", {})
    engine_tag = state.get("engine_used", "")

    for idx in target_indices:
        doc = docs[idx]
        sys_prompt = doc.get("instruction", SYSTEM_PROMPT)
        if attempt > 0 and idx in prev_audits and prev_audits[idx].get("issues"):
            feedback = "; ".join(prev_audits[idx]["issues"])
            sys_prompt += (
                f"\n[Reflection Feedback - Attempt {attempt + 1}] "
                f"Previous output failed verification: {feedback}. "
                f"Output ONLY raw JSON with exact verbatim entities from the sentence "
                f"and one valid relation from: {', '.join(sorted(VALID_RELS))}."
            )

        # Optional interactive demo: inject 1 realistic hallucination on Pass 1 Doc #0
        if state.get("simulate_retry") and attempt == 0 and idx == 0:
            raw = _build_simulated_defect(doc)
            active_mode = ENGINE_CONFIG.resolve_active_mode()
            call_tag = "vLLM FP8" if active_mode == "vllm" else ("Demo Replay (离线)" if active_mode == "demo" else ENGINE_CONFIG.model_name)
            call_ms = 0.4
            injected = True
        else:
            injected = False
            try:
                raw, call_tag, call_ms = _call_llm_raw(
                    sys_prompt,
                    doc["input"],
                    doc_gold=doc.get("gold_output"),
                )
            except Exception as exc:
                raw = f"__ENGINE_ERROR__: {exc}"
                call_tag = "调用异常"
                call_ms = 0.0

        engine_tag = call_tag
        extractions[idx] = {
            "doc_index": idx,
            "doc_id": doc["doc_id"],
            "raw": raw,
            "attempt": attempt + 1,
            "ms": call_ms,
            "simulated_defect": injected,
            "feedback_injected": attempt > 0,
        }

    ms = round((time.perf_counter() - t0) * 1000.0, 2)
    timings = dict(state.get("node_timings", {}))
    timings["extract"] = round(timings.get("extract", 0.0) + ms, 2)
    scope_note = (
        f"第 {attempt + 1} 轮精准返工：只重做 {len(target_indices)} 条出错句子（已附上错因提示）"
        if attempt > 0
        else f"通过 {engine_tag} 读取并提取 {len(target_indices)} 句概念关系"
    )
    step = {
        "node": "extract",
        "title": f"第 2 步 · 提取概念关系 (第 {attempt + 1} 轮)",
        "status": "ok" if attempt == 0 else "retry",
        "ms": ms,
        "detail": scope_note,
    }
    return {
        **state,
        "extractions": extractions,
        "engine_used": engine_tag,
        "node_timings": timings,
        "trajectory": state["trajectory"] + [step],
    }


def verify_node(state: AgentState) -> AgentState:
    t0 = time.perf_counter()
    docs = state["retrieved_docs"]
    extractions = state["extractions"]
    audits = dict(state.get("audits", {}))
    retry_history = list(state.get("retry_history", []))
    failed: List[int] = []
    round_num = state["retry_count"] + 1

    for idx, doc in enumerate(docs):
        ext = extractions.get(idx)
        if not ext:
            failed.append(idx)
            continue
        raw = ext["raw"]
        if raw.startswith("__ENGINE_ERROR__"):
            audit = {
                "passed": False,
                "triple": None,
                "parsed": None,
                "raw": raw,
                "checks": {
                    "json_schema": {"ok": False, "label": "JSON Schema 严格校验", "detail": raw.replace("__ENGINE_ERROR__: ", "推理接口调用失败: ")},
                    "relation_enum": {"ok": False, "label": "7 类学术关系枚举校验", "detail": "跳过"},
                    "entity_grounding": {"ok": False, "label": "原文 Span 零幻觉核验", "detail": "跳过"},
                },
                "head_offset": None,
                "tail_offset": None,
                "issues": [raw.replace("__ENGINE_ERROR__: ", "推理接口失败: ")],
            }
        else:
            audit = verify_extraction(raw, doc["marked"])

        audit["doc_index"] = idx
        audit["doc_id"] = doc["doc_id"]
        audit["attempt"] = ext["attempt"]
        audit["simulated_defect"] = ext.get("simulated_defect", False)

        # Record reflection recovery diff when previously failed doc gets re-checked
        if idx in audits and not audits[idx]["passed"] and ext["attempt"] > audits[idx]["attempt"]:
            retry_history.append(
                {
                    "doc_index": idx,
                    "doc_id": doc["doc_id"],
                    "round_from": audits[idx]["attempt"],
                    "round_to": ext["attempt"],
                    "before_raw": audits[idx]["raw"],
                    "before_issues": audits[idx]["issues"],
                    "after_raw": audit["raw"],
                    "recovered": audit["passed"],
                    "simulated": audits[idx].get("simulated_defect", False),
                }
            )

        audits[idx] = audit
        if not audit["passed"]:
            failed.append(idx)

    ms = round((time.perf_counter() - t0) * 1000.0, 2)
    timings = dict(state.get("node_timings", {}))
    timings["verify"] = round(timings.get("verify", 0.0) + ms, 2)
    passed_cnt = len(docs) - len(failed)
    will_retry = bool(failed) and state["retry_count"] < state.get("max_retries", 2)

    if not failed:
        status_txt = f"全部通过 3 道防编造质检 ({passed_cnt}/{len(docs)})"
        status_kind = "ok"
    elif will_retry:
        status_txt = f"拦下 {len(failed)} 条写错的句子（通过 {passed_cnt}/{len(docs)}），退回第 2 步重写"
        status_kind = "warn"
    else:
        status_txt = f"已达最大返工次数，通过 {passed_cnt}/{len(docs)}，已过滤 {len(failed)} 条异常"
        status_kind = "warn"

    step = {
        "node": "verify",
        "title": f"第 3 步 · 三道自动复查 (第 {round_num} 轮)",
        "status": status_kind,
        "ms": ms,
        "detail": status_txt,
    }
    return {
        **state,
        "audits": audits,
        "failed_indices": failed,
        "retry_count": state["retry_count"] + (1 if failed else 0),
        "retry_history": retry_history,
        "node_timings": timings,
        "trajectory": state["trajectory"] + [step],
    }


def should_retry(state: AgentState) -> str:
    if state["failed_indices"] and state["retry_count"] <= state.get("max_retries", 2):
        # Abort retry immediately on hard network error so UI fails fast
        for idx in state["failed_indices"]:
            raw = state["extractions"].get(idx, {}).get("raw", "")
            if raw.startswith("__ENGINE_ERROR__"):
                return "report"
        return "extract"
    return "report"


def report_node(state: AgentState) -> AgentState:
    t0 = time.perf_counter()
    docs = state["retrieved_docs"]
    audits = state["audits"]

    dedup: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for idx, doc in enumerate(docs):
        audit = audits.get(idx)
        if not audit or not audit.get("passed") or not audit.get("triple"):
            continue
        tr = audit["triple"]
        key = (tr["head"], tr["relation"], tr["tail"])
        rel_meta = RELATION_MAP.get(tr["relation"], {})
        if key not in dedup:
            dedup[key] = {
                "id": f"t-{len(dedup) + 1}",
                "head": tr["head"],
                "relation": tr["relation"],
                "relation_zh": rel_meta.get("zh", tr["relation"]),
                "color": rel_meta.get("color", "#475569"),
                "bg": rel_meta.get("bg", "#F1F5F9"),
                "border": rel_meta.get("border", "#CBD5E1"),
                "tail": tr["tail"],
                "doc_indices": [idx],
                "doc_ids": [doc["doc_id"]],
                "source": doc["source"],
                "recovered_by_retry": audit.get("attempt", 1) > 1,
                "head_offset": audit.get("head_offset"),
                "tail_offset": audit.get("tail_offset"),
            }
        else:
            if idx not in dedup[key]["doc_indices"]:
                dedup[key]["doc_indices"].append(idx)
                dedup[key]["doc_ids"].append(doc["doc_id"])

    triples = list(dedup.values())

    # Deterministic, zero-hallucination graph synthesis in Chinese
    degree: Counter = Counter()
    rel_counts: Counter = Counter()
    for t in triples:
        degree[t["head"]] += 1
        degree[t["tail"]] += 1
        rel_counts[t["relation"]] += 1

    hub_entity, hub_deg = degree.most_common(1)[0] if degree else ("", 0)
    top_rels = [
        f"「{RELATION_MAP[code]['zh']}」（{cnt} 条）"
        for code, cnt in rel_counts.most_common(3)
        if code in RELATION_MAP
    ]
    recovered_cnt = sum(1 for h in state.get("retry_history", []) if h.get("recovered"))

    if triples:
        synth = (
            f"围绕「{state['query']}」，助手共找出 {len(docs)} 句最相关的英文论文，"
            f"经过 3 道防编造质检后，确认提取出 {len(triples)} 条准确关系，连接了 {len(degree)} 个核心概念。"
        )
        if top_rels:
            synth += f" 最常见的关系是：{'、'.join(top_rels)}。"
        if hub_entity and hub_deg >= 2:
            synth += f" 其中最核心的概念是「{hub_entity}」（一共连出了 {hub_deg} 条关系）。"
        if recovered_cnt > 0:
            synth += f" 值得一提的是，本次质检自动拦下并返工修复了 {recovered_cnt} 条原本写错的句子。"
    else:
        synth = (
            f"本次找到了 {len(docs)} 句相关论文，但没有通过全部 3 道防编造质检的关系。"
            "请点右侧「运行与复查记录」查看原因，或点击右上角切换回离线演示模式。"
        )

    # ScholarQA-style thematic sections with grounded [1]/[2] citation markers
    sec_defs = [
        ("methods", "方法与用途", "哪些方法/工具被用来解决什么问题", {"USED-FOR"}),
        ("compare", "效果横向对比", "论文中对哪些方法做了对比或优于比较", {"COMPARE"}),
        ("structure", "模块组成与归属", "子模块集成关系与大小概念归属", {"PART-OF", "HYPONYM-OF"}),
        ("eval", "评测与指标", "用什么分数或基准衡量系统表现", {"EVALUATE-FOR"}),
        ("other", "属性特征与协同", "固有特征描述或并列配合模块", {"FEATURE-OF", "CONJUNCTION"}),
    ]
    verb_zh = {
        "USED-FOR": "被用于解决 / 服务于",
        "COMPARE": "在实验中横向对比 / 优于",
        "PART-OF": "作为组成部分集成于",
        "HYPONYM-OF": "属于其具体子类 / 代表：",
        "FEATURE-OF": "是其关键属性 / 特征：",
        "CONJUNCTION": "并列配合使用：",
        "EVALUATE-FOR": "用于评测 / 衡量",
    }
    sections: List[Dict[str, Any]] = []
    for sec_id, sec_title, sec_hint, rel_set in sec_defs:
        items = []
        for t in triples:
            if t["relation"] in rel_set:
                cites = [i + 1 for i in t["doc_indices"]]
                items.append(
                    {
                        "triple_id": t["id"],
                        "head": t["head"],
                        "tail": t["tail"],
                        "relation": t["relation"],
                        "relation_zh": t["relation_zh"],
                        "verb_zh": verb_zh.get(t["relation"], "关联"),
                        "citations": cites,
                        "doc_indices": t["doc_indices"],
                        "recovered": t["recovered_by_retry"],
                    }
                )
        if items:
            sections.append(
                {
                    "id": sec_id,
                    "title": sec_title,
                    "hint": sec_hint,
                    "items": items,
                }
            )

    # SciAgents-style deterministic multi-hop reasoning chain discovery (2-hop / 3-hop)
    adj: Dict[str, List[Dict[str, Any]]] = {}
    for t in triples:
        adj.setdefault(t["head"], []).append(t)

    found_paths: List[List[Dict[str, Any]]] = []

    def _dfs(curr: str, visited_nodes: set, path_edges: List[Dict[str, Any]]) -> None:
        if len(path_edges) >= 2:
            found_paths.append(list(path_edges))
        if len(path_edges) >= 3:
            return
        for edge in adj.get(curr, []):
            nxt = edge["tail"]
            if nxt in visited_nodes:
                continue
            visited_nodes.add(nxt)
            path_edges.append(edge)
            _dfs(nxt, visited_nodes, path_edges)
            path_edges.pop()
            visited_nodes.remove(nxt)

    for start_node in list(adj.keys()):
        _dfs(start_node, {start_node}, [])

    # Keep top 3 longest distinct chains
    found_paths.sort(key=lambda p: len(p), reverse=True)
    multi_hop_paths: List[Dict[str, Any]] = []
    seen_sigs = set()
    for p in found_paths:
        sig = tuple(e["id"] for e in p)
        if any(set(sig).issubset(set(s)) for s in seen_sigs):
            continue
        seen_sigs.add(sig)
        cites = sorted({i + 1 for e in p for i in e["doc_indices"]})
        multi_hop_paths.append(
            {
                "hops": len(p),
                "nodes": [p[0]["head"]] + [e["tail"] for e in p],
                "edges": [
                    {
                        "id": e["id"],
                        "relation": e["relation"],
                        "relation_zh": e["relation_zh"],
                        "color": e["color"],
                    }
                    for e in p
                ],
                "citations": cites,
            }
        )
        if len(multi_hop_paths) >= 3:
            break

    ms = round((time.perf_counter() - t0) * 1000.0, 2)
    timings = dict(state.get("node_timings", {}))
    timings["report"] = ms
    step = {
        "node": "report",
        "title": "第 4 步 · 生成图谱与中文总结",
        "status": "ok" if triples else "warn",
        "ms": ms,
        "detail": f"整理出 {len(degree)} 个概念、{len(triples)} 条可核对关系与 {len(multi_hop_paths)} 条关联链",
    }
    summary = {
        "synthesis_zh": synth,
        "doc_count": len(docs),
        "triple_count": len(triples),
        "entity_count": len(degree),
        "pass_count": len(docs) - len(state["failed_indices"]),
        "fail_count": len(state["failed_indices"]),
        "recovered_count": recovered_cnt,
        "hub_entity": hub_entity,
        "hub_degree": hub_deg,
        "relation_counts": dict(rel_counts),
        "sections": sections,
        "multi_hop_paths": multi_hop_paths,
    }
    return {
        **state,
        "verified_triples": triples,
        "summary": summary,
        "node_timings": timings,
        "trajectory": state["trajectory"] + [step],
    }


class _FallbackCompiledGraph:
    """Equivalent state-machine runner when langgraph is not installed locally."""

    def invoke(self, initial_state: AgentState) -> AgentState:
        state = retrieve_node(initial_state)
        while True:
            state = extract_node(state)
            state = verify_node(state)
            nxt = should_retry(state)
            if nxt == "report":
                break
        return report_node(state)


def _compile_agent() -> Any:
    if HAS_LANGGRAPH and _LG_StateGraph is not None:
        builder = _LG_StateGraph(AgentState)
        builder.add_node("retrieve", retrieve_node)
        builder.add_node("extract", extract_node)
        builder.add_node("verify", verify_node)
        builder.add_node("report", report_node)
        builder.set_entry_point("retrieve")
        builder.add_edge("retrieve", "extract")
        builder.add_edge("extract", "verify")
        builder.add_conditional_edges("verify", should_retry, {"extract": "extract", "report": "report"})
        builder.add_edge("report", _LG_END)
        return builder.compile()
    return _FallbackCompiledGraph()


agent = _compile_agent()


def run_agent_query(
    query: str,
    top_k: int = 5,
    corpus_key: Optional[str] = None,
    simulate_retry: bool = False,
) -> Dict[str, Any]:
    """Execute full 4-node LangGraph workflow and return clean JSON payload."""
    clean_q = (query or "").strip() or "visual object tracking particle filter"
    t0 = time.perf_counter()
    res = agent.invoke(
        {
            "query": clean_q,
            "top_k": max(1, min(int(top_k), 10)),
            "corpus_key": corpus_key or "",
            "simulate_retry": bool(simulate_retry),
            "max_retries": 2,
            "active_corpus": "",
            "zh_expansions": [],
            "retrieved_docs": [],
            "extractions": {},
            "audits": {},
            "failed_indices": [],
            "retry_count": 0,
            "retry_history": [],
            "verified_triples": [],
            "summary": {},
            "node_timings": {},
            "engine_used": "",
            "trajectory": [],
        }
    )
    total_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    docs_out: List[Dict[str, Any]] = []
    for idx, d in enumerate(res["retrieved_docs"]):
        audit = res["audits"].get(idx, {})
        docs_out.append(
            {
                "index": idx,
                "doc_id": d["doc_id"],
                "topic": d["topic"],
                "source": d["source"],
                "clean": d["clean"],
                "marked": d["marked"],
                "head_span": d["head_span"],
                "tail_span": d["tail_span"],
                "marked_head": d["marked_head"],
                "marked_tail": d["marked_tail"],
                "bm25_score": d["bm25_score"],
                "relevance_pct": d["relevance_pct"],
                "audit": audit,
            }
        )

    return {
        "query": clean_q,
        "active_corpus": res["active_corpus"],
        "zh_expansions": res["zh_expansions"],
        "engine_used": res["engine_used"],
        "active_mode": ENGINE_CONFIG.resolve_active_mode(),
        "total_ms": total_ms,
        "node_timings": res["node_timings"],
        "retry_triggered": bool(res["retry_history"]),
        "retry_count": len(res["retry_history"]),
        "retry_history": res["retry_history"],
        "trajectory": res["trajectory"],
        "triples": res["verified_triples"],
        "docs": docs_out,
        "summary": res["summary"],
    }


E2E_GRAPH_SYSTEM_PROMPT = (
    "You are an expert scientific knowledge graph extraction model. "
    "Given a raw, unmarked scientific passage (sentence or abstract paragraph), "
    "jointly identify scientific entities and extract ALL semantic relation triples "
    "present in the text using the 7-class SciERC ontology: "
    "USED-FOR, COMPARE, PART-OF, HYPONYM-OF, FEATURE-OF, CONJUNCTION, EVALUATE-FOR. "
    'Strict rules: 1) Output ONLY a valid JSON object of the form '
    '{"triples": [{"head": "...", "relation": "...", "tail": "..."}]}; '
    '2) Every "head" and "tail" MUST be an exact verbatim span copied from the passage '
    "(resolve pronouns like 'it' or 'the proposed method' to explicit named entities when present in the passage, "
    "otherwise copy the exact span); "
    "3) Order triples by their appearance in the passage and do NOT output markdown code fences."
)


def verify_multi_triple_extraction(raw_output: str, clean_passage: str) -> Dict[str, Any]:
    """Run 3-gate anti-hallucination audit on an unmarked multi-triple JSON output."""
    text = (clean_passage or "").strip()
    raw_s = (raw_output or "").strip()
    has_fence = raw_s.startswith("```")

    parsed_list: Optional[List[Dict[str, Any]]] = None
    json_ok = False
    json_msg = ""

    if has_fence:
        json_msg = "输出包含多余 Markdown 代码块围栏 (```)，违反纯 JSON 规范"
    else:
        try:
            cand = json.loads(raw_s)
            if isinstance(cand, dict) and isinstance(cand.get("triples"), list):
                parsed_list = cand["triples"]
                json_ok = True
            elif isinstance(cand, list):
                parsed_list = cand
                json_ok = True
            else:
                json_msg = 'JSON 顶层需包含 "triples" 数组字段'
        except Exception as exc:
            json_msg = f"JSON 解析失败: {exc}"

    valid_triples: List[Dict[str, Any]] = []
    hallucinated_spans: List[str] = []
    invalid_relations: List[str] = []
    issues: List[str] = []

    if not json_ok or parsed_list is None:
        issues.append(json_msg or "非合法 JSON")
    else:
        json_msg = f"通过 · 解析到 {len(parsed_list)} 条候选三元组"
        seen_keys = set()
        for idx, item in enumerate(parsed_list):
            if not isinstance(item, dict):
                issues.append(f"第 {idx + 1} 项不是 JSON 对象")
                continue
            if not all(isinstance(item.get(k), str) for k in ("head", "tail", "relation")):
                issues.append(f"第 {idx + 1} 项的字段必须是字符串")
                continue
            h, t, r = (item[k].strip() for k in ("head", "tail", "relation"))
            if not h or not t or not r:
                issues.append(f"第 {idx + 1} 项存在空字段")
                continue
            if r not in VALID_RELS:
                invalid_relations.append(r)
                continue
            # A verbatim evaluation must also preserve the source's casing.
            h_pos = text.find(h)
            t_pos = text.find(t)

            if h_pos < 0:
                hallucinated_spans.append(h)
                continue
            if t_pos < 0:
                hallucinated_spans.append(t)
                continue

            key = (h.lower(), r, t.lower())
            if key not in seen_keys:
                seen_keys.add(key)
                valid_triples.append(
                    {
                        "head": h,
                        "relation": r,
                        "tail": t,
                        "head_offset": [h_pos, h_pos + len(h)],
                        "tail_offset": [t_pos, t_pos + len(t)],
                    }
                )

        if invalid_relations:
            issues.append(f"非法关系类别: {invalid_relations}")
        if hallucinated_spans:
            issues.append(f"拦截原文不存在的编造/改写实体: {hallucinated_spans[:4]}")

    schema_ok = json_ok and all(isinstance(x, dict) and all(isinstance(x.get(k), str) and x[k].strip()
                                  for k in ("head", "tail", "relation")) for x in (parsed_list or []))
    rel_ok = schema_ok and not invalid_relations
    ent_ok = schema_ok and not hallucinated_spans
    passed = schema_ok and rel_ok and ent_ok

    return {
        "passed": passed,
        "triples": valid_triples,
        "total_predicted": len(parsed_list or []),
        "valid_count": len(valid_triples),
        "hallucinated_spans": hallucinated_spans,
        "invalid_relations": invalid_relations,
        "raw": raw_s,
        "checks": {
            "json_schema": {"ok": schema_ok, "label": "第 1 关 · 多三元组 JSON Schema 校验", "detail": json_msg if schema_ok else "输出结构或字段无效"},
            "relation_enum": {
                "ok": rel_ok,
                "label": "第 2 关 · 7 类学术关系本体校验",
                "detail": "通过 · 全部属于 7 类标准关系" if rel_ok else f"存在越界关系: {invalid_relations}",
            },
            "entity_grounding": {
                "ok": ent_ok,
                "label": "第 3 关 · 原文逐字 Span 零幻觉核验",
                "detail": (
                    f"通过 · {len(valid_triples)} 条三元组实体全部精确锚定原文"
                    if ent_ok
                    else (f"拦截幻觉实体: {hallucinated_spans[:3]}" if hallucinated_spans else "未抽出有效原文三元组")
                ),
            },
        },
        "issues": issues,
    }


def extract_unmarked_graph(passage: str) -> Dict[str, Any]:
    """End-to-End unmarked sentence/paragraph multi-triple graph extractor with 3-gate verification."""
    clean_p = strip_sentence_prefix(passage)
    clean_p = re.sub(r"\[\[\s*(.*?)\s*\]\]", r"\1", clean_p)
    clean_p = re.sub(r"<<\s*(.*?)\s*>>", r"\1", clean_p)
    clean_p = re.sub(r"\s+", " ", clean_p).strip()
    if len(clean_p) < 12:
        return {"ok": False, "error": "请输入至少包含完整学术句的英文科研片段。"}

    active = ENGINE_CONFIG.resolve_active_mode()
    t0 = time.perf_counter()
    if active == "demo":
        # Offline lookup across loaded SciERC / demo sentences matching passage substrings
        matched: List[Dict[str, str]] = []
        seen_k = set()
        low_p = clean_p.lower()
        for marked_k, gold_obj in CORPUS_STORE.gold_lookup.items():
            c_sent = parse_marked_sentence(marked_k)["clean"]
            if c_sent and c_sent.lower() in low_p:
                k = (gold_obj["head"].lower(), gold_obj["relation"], gold_obj["tail"].lower())
                if k not in seen_k:
                    seen_k.add(k)
                    matched.append({"head": gold_obj["head"], "relation": gold_obj["relation"], "tail": gold_obj["tail"]})
        if not matched:
            # Lightweight NP/acronym heuristic fallback for custom offline text
            cands = re.findall(r"\b(?:[A-Z][A-Za-z0-9\-]{1,18}(?:\s+[A-Za-z0-9\-]+){0,2}|[a-z]{4,}(?:\s+[a-z]{4,}){1,2})\b", clean_p)
            uniq = [c for c in dict.fromkeys(cands) if c.lower() not in {"this paper", "in this", "results show", "experiments show", "however", "moreover"}]
            if len(uniq) >= 2:
                rel = _heuristic_demo_relation(clean_p, uniq[0], uniq[1])
                matched.append({"head": uniq[0], "relation": rel, "tail": uniq[1]})
        raw_out = json.dumps({"triples": matched}, ensure_ascii=False)
        engine_tag = "Demo Replay (离线多三元组)"
    else:
        try:
            raw_out, engine_tag, _ = _call_llm_raw(E2E_GRAPH_SYSTEM_PROMPT, f"Passage: {clean_p}", max_tokens=2048)
            # Strip optional markdown code fences if a general cloud API added them, then re-serialize cleanly
            m_fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", raw_out)
            if m_fence:
                raw_out = m_fence.group(1).strip()
        except Exception as exc:
            return {"ok": False, "error": f"端到端图谱抽取调用失败: {exc}", "clean": clean_p}

    ms = round((time.perf_counter() - t0) * 1000.0, 1)
    audit = verify_multi_triple_extraction(raw_out, clean_p)
    return {
        "ok": audit["passed"],
        "ms": ms,
        "engine_used": engine_tag,
        "active_mode": active,
        "clean": clean_p,
        "triples": audit["triples"],
        "audit": audit,
    }


def extract_single_sentence(
    sentence: str,
    head: Optional[str] = None,
    tail: Optional[str] = None,
    simulate_hallucination: bool = False,
) -> Dict[str, Any]:
    """Run extraction accepting [[ ]]/<< >>, plain + head/tail, OR unmarked end-to-end passage!"""
    raw_sent = (sentence or "").strip()
    if not raw_sent:
        return {"ok": False, "error": "请输入英文科研句子或摘要段落。"}

    if head and tail:
        marked, err = inject_entity_markers(raw_sent, head, tail)
        if err or not marked:
            return {"ok": False, "error": err or "实体标注失败。"}
    else:
        parsed = parse_marked_sentence(raw_sent)
        if not parsed["has_markers"]:
            # Upgrade v4.0: seamlessly execute End-to-End Unmarked Multi-Triple Extraction!
            e2e = extract_unmarked_graph(raw_sent)
            if not e2e.get("ok"):
                return e2e
            if not e2e["triples"]:
                return {**e2e, "mode": "e2e_unmarked_multi_triple", "result": {}, "marked": e2e["clean"]}
            first_tr = e2e["triples"][0]
            rel_meta = RELATION_MAP.get(first_tr["relation"])
            return {
                "ok": True,
                "mode": "e2e_unmarked_multi_triple",
                "ms": e2e["ms"],
                "engine_used": e2e["engine_used"],
                "active_mode": e2e["active_mode"],
                "clean": e2e["clean"],
                "marked": e2e["clean"],
                "head_span": first_tr.get("head_offset"),
                "tail_span": first_tr.get("tail_offset"),
                "result": {k: first_tr[k] for k in ("head", "relation", "tail")},
                "triples": e2e["triples"],
                "relation_meta": rel_meta,
                "raw": e2e["audit"]["raw"],
                "audit": e2e["audit"],
            }
        marked = parsed["marked"]

    parsed_final = parse_marked_sentence(marked)
    t0 = time.perf_counter()
    try:
        if simulate_hallucination:
            raw_out = _build_simulated_defect(parsed_final)
            engine_tag = "模拟 Base 幻觉输出"
            call_ms = 0.5
        else:
            raw_out, engine_tag, call_ms = _call_llm_raw(SYSTEM_PROMPT, f"Sentence: {marked}")
    except Exception as exc:
        return {
            "ok": False,
            "ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "error": f"推理接口调用失败：{exc}。可在右上角「引擎配置」检查服务或切回离线演示模式。",
            "marked": marked,
            "clean": parsed_final["clean"],
        }

    audit = verify_extraction(raw_out, marked)
    rel_meta = None
    if audit.get("triple"):
        rel_meta = RELATION_MAP.get(audit["triple"]["relation"])

    return {
        "ok": audit["passed"],
        "ms": call_ms,
        "engine_used": engine_tag,
        "active_mode": ENGINE_CONFIG.resolve_active_mode(),
        "marked": marked,
        "clean": parsed_final["clean"],
        "head_span": parsed_final["head_span"],
        "tail_span": parsed_final["tail_span"],
        "result": audit["triple"] or audit["parsed"],
        "relation_meta": rel_meta,
        "raw": audit["raw"],
        "audit": audit,
    }


def test_engine_connection(
    mode: str,
    api_url: str,
    api_key: str,
    model_name: str,
) -> Dict[str, Any]:
    """Non-destructive connectivity check for the UI Engine Settings modal."""
    m = (mode or "auto").strip().lower()
    if m == "demo":
        return {"ok": True, "ms": 0.1, "message": "离线演示模式已就绪（无需 GPU 或 API Key）。"}

    u = (api_url or "").strip()
    parsed = urlparse(u)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return {"ok": False, "ms": 0.0, "message": "API 地址格式不正确，请以 http:// 或 https:// 开头。"}

    t0 = time.perf_counter()
    if m == "vllm" or (parsed.hostname in ("127.0.0.1", "localhost") and (not api_key or api_key == "EMPTY")):
        health_url = f"{parsed.scheme}://{parsed.netloc}/health"
        try:
            r = requests.get(health_url, timeout=3.0)
            ms = round((time.perf_counter() - t0) * 1000.0, 1)
            if r.status_code == 200:
                return {"ok": True, "ms": ms, "message": f"本地 vLLM 服务连接成功 ({health_url}, {ms} ms)。"}
            return {"ok": False, "ms": ms, "message": f"vLLM 返回状态码 HTTP {r.status_code}。"}
        except Exception as exc:
            return {"ok": False, "ms": 0.0, "message": f"无法连接本地 vLLM ({health_url})：{exc}"}

    effective_key = api_key.strip()
    if "..." in effective_key or not effective_key:
        effective_key = ENGINE_CONFIG.api_key
    if not effective_key or effective_key == "EMPTY":
        return {"ok": False, "ms": 0.0, "message": "请填写有效的 API Key（sk-...）。"}

    try:
        r = requests.post(
            u,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {effective_key}"},
            json={
                "model": model_name.strip(),
                "messages": [{"role": "user", "content": "Reply with OK"}],
                "max_tokens": 8,
                "temperature": 0.0,
            },
            timeout=15.0,
        )
        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        if r.status_code == 200:
            return {"ok": True, "ms": ms, "message": f"云端 API 连接成功（模型 {model_name}，响应 {ms} ms）。"}
        snippet = r.text[:160].replace("\n", " ")
        return {"ok": False, "ms": ms, "message": f"API 返回 HTTP {r.status_code}：{snippet}"}
    except Exception as exc:
        return {"ok": False, "ms": 0.0, "message": f"请求失败：{exc}"}
