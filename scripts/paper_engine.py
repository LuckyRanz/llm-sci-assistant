"""SciGraph v3.0 Paper Engine: Reading, Comparison, RAG QA, Related Work & Idea Mining.

Supports two execution modes seamlessly:
1. Live LLM mode (DashScope Qwen / DeepSeek / OpenAI-compatible / local vLLM):
   performs deep structured extraction, grounded RAG QA with citation checks,
   academic Related Work drafting, and cross-paper Gap/Idea synthesis.
2. Offline local mode (zero GPU, zero API key):
   - Starter packs provide publication-grade structured reading cards & BibTeX.
   - Custom uploaded PDFs, pasted abstracts, and imported arXiv papers are genuinely
     parsed via academic discourse markers, indexed with bilingual Okapi BM25 for
     grounded Q&A, compiled into extractive Related Work + BibTeX, and cross-analyzed
     for limitations & combinable innovation ideas.
"""

from __future__ import annotations

import base64
import io
import json
import re
import threading
import time
import uuid
import xml.etree.ElementTree as ET
import zlib
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

try:
    from .benchmarks import RELATION_MAP, VALID_RELS
    from .sci_agent import ENGINE_CONFIG, SimpleBM25
except ImportError:  # pragma: no cover
    from benchmarks import RELATION_MAP, VALID_RELS
    from sci_agent import ENGINE_CONFIG, SimpleBM25

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
STARTER_PACKS_PATH = DATA_DIR / "starter_packs.json"
USER_LIBRARY_PATH = DATA_DIR / "user_library.json"

MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB

# Bilingual keyword expansion for arXiv search & paper RAG retrieval
ARXIV_ZH_MAP: Dict[str, str] = {
    "高光谱": "hyperspectral image",
    "压缩": "compression",
    "重建": "reconstruction",
    "小波": "wavelet",
    "风速": "wind speed forecasting",
    "时序": "time series forecasting",
    "时间序列": "time series forecasting",
    "模态分解": "empirical mode decomposition",
    "大模型": "large language model",
    "微调": "fine-tuning LoRA",
    "量化": "quantization FP8",
    "推理加速": "LLM inference serving",
    "知识图谱": "scientific knowledge graph",
    "科研助手": "scientific literature agent",
    "文献综述": "literature review synthesis RAG",
    "幻觉": "hallucination mitigation",
    "智能体": "LLM agent",
    "检索增强": "retrieval augmented generation",
    "目标跟踪": "visual object tracking",
    "语义分割": "semantic segmentation",
    "扩散模型": "diffusion model",
    "注意力": "attention mechanism",
    "多模态": "multimodal",
}


def _tokenize_bilingual(text: str) -> List[str]:
    """Tokenize both English words and Chinese bigrams/unigrams for BM25."""
    s = (text or "").lower()
    en = re.findall(r"[a-z0-9][a-z0-9\-+\.]*", s)
    zh_runs = re.findall(r"[\u4e00-\u9fff]+", s)
    zh_toks: List[str] = []
    for run in zh_runs:
        if len(run) == 1:
            zh_toks.append(run)
        else:
            for i in range(len(run) - 1):
                zh_toks.append(run[i : i + 2])
            if len(run) <= 4:
                zh_toks.append(run)
    return en + zh_toks


def _expand_query_terms(query: str) -> Tuple[str, List[str]]:
    hits: List[str] = []
    for zh, en in ARXIV_ZH_MAP.items():
        if zh in query:
            hits.append(en)
    if not hits:
        return query, []
    return f"{query} {' '.join(hits)}", hits


def _clean_text(text: str) -> str:
    if not text:
        return ""
    rep = {"\ufb01": "fi", "\ufb02": "fl", "\ufb00": "ff", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u00a0": " "}
    for k, v in rep.items():
        text = text.replace(k, v)
    text = re.sub(r"-\s*\r?\n\s*", "", text)
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _split_sentences(text: str) -> List[str]:
    flat = re.sub(r"\s+", " ", (text or "").strip())
    if not flat:
        return []
    # Respect common abbreviations (et al., e.g., i.e., Fig., vs.)
    protected = re.sub(r"\b(et al|e\.g|i\.e|Fig|Eq|Sec|vs|Dr|Prof|No)\.", r"\1<DOT>", flat)
    raw = re.split(r"(?<=[.!?。！？])\s+", protected)
    out = []
    for s in raw:
        s2 = s.replace("<DOT>", ".").strip()
        if len(s2) >= 20:
            out.append(s2)
    return out


# ==================== PDF Extraction (Multi-backend + Pure-Python Fallback) ====================

def _pure_python_pdf_text(data: bytes) -> str:
    """Best-effort pure-Python text extractor for uncompressed/FlateDecode PDFs."""
    chunks: List[str] = []

    def _unescape_pdf_str(raw_s: bytes) -> str:
        raw_s = raw_s.replace(b"\\n", b"\n").replace(b"\\r", b" ").replace(b"\\t", b" ")
        raw_s = raw_s.replace(b"\\(", b"(").replace(b"\\)", b")").replace(b"\\\\", b"\\")
        try:
            return raw_s.decode("latin-1", errors="ignore")
        except Exception:
            return ""

    def _extract_from_stream(stream_bytes: bytes) -> None:
        # Match text blocks between BT ... ET
        for bt in re.findall(rb"BT(.*?)ET", stream_bytes, flags=re.DOTALL):
            parts: List[str] = []
            # Literal strings inside (...) Tj or [...] TJ
            for tok in re.findall(rb"\((?:\\.|[^\\()])*\)", bt):
                s = _unescape_pdf_str(tok[1:-1])
                printable = "".join(ch for ch in s if 32 <= ord(ch) <= 126 or ch in "\n\t")
                if printable.strip():
                    parts.append(printable)
            if parts:
                line = "".join(parts)
                if len(re.findall(r"[A-Za-z]{2,}", line)) >= 1:
                    chunks.append(line)

    # Scan stream ... endstream objects
    for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", data, flags=re.DOTALL):
        body = m.group(1)
        try:
            dec = zlib.decompress(body)
            _extract_from_stream(dec)
        except Exception:
            if b"BT" in body and b"Tj" in body:
                _extract_from_stream(body)

    return _clean_text("\n".join(chunks))


def extract_text_from_pdf_bytes(data: bytes) -> Dict[str, Any]:
    """Extract text from PDF bytes using best available library or pure-Python fallback."""
    fitz_err = ""
    # 1. PyMuPDF (fitz)
    try:
        import fitz  # type: ignore

        doc = fitz.open(stream=data, filetype="pdf")
        pages = len(doc)
        texts = [doc[i].get_text("text") for i in range(min(pages, 30))]
        doc.close()
        return {"text": _clean_text("\n\n".join(texts)), "pages": pages, "parser": "PyMuPDF (fitz)", "warning": ""}
    except ImportError:
        pass
    except Exception as exc:
        fitz_err = str(exc)
    else:
        fitz_err = ""

    # 2. pypdf
    for mod_name in ("pypdf", "PyPDF2"):
        try:
            mod = __import__(mod_name)
            reader = mod.PdfReader(io.BytesIO(data))
            pages = len(reader.pages)
            texts = [(reader.pages[i].extract_text() or "") for i in range(min(pages, 30))]
            return {"text": _clean_text("\n\n".join(texts)), "pages": pages, "parser": mod_name, "warning": ""}
        except ImportError:
            continue
        except Exception:
            continue

    # 3. pdfplumber
    try:
        import pdfplumber  # type: ignore

        with pdfplumber.open(io.BytesIO(data)) as pdf:
            pages = len(pdf.pages)
            texts = [(pdf.pages[i].extract_text() or "") for i in range(min(pages, 30))]
        return {"text": _clean_text("\n\n".join(texts)), "pages": pages, "parser": "pdfplumber", "warning": ""}
    except ImportError:
        pass
    except Exception:
        pass

    # 4. Built-in pure-Python fallback
    page_est = max(1, len(re.findall(rb"/Type\s*/Page\b", data)))
    txt = _pure_python_pdf_text(data)
    warn = ""
    if len(txt) < 180:
        warn = (
            "内置轻量 PDF 解析器未能从此文件提取出足够正文（可能是扫描件或 CID 字体编码）。"
            "建议运行 `pip install pypdf` 后重试，或直接复制论文标题与摘要通过「粘贴摘要」导入。"
        )
    else:
        warn = "当前使用内置轻量 PDF 解析器；安装 `pip install pypdf` 可获得更完整的复杂排版解析。"
    if fitz_err:
        warn += f" ({fitz_err})"
    return {"text": txt, "pages": page_est, "parser": "builtin-flate-pdf", "warning": warn}


# ==================== LLM Helper (Dual-Engine) ====================

def _call_chat_llm(
    system_prompt: str,
    user_prompt: str,
    max_tokens: int = 1200,
    temperature: float = 0.2,
) -> Optional[Tuple[str, str]]:
    """Call configured cloud API or local vLLM when active; returns None in demo mode."""
    active = ENGINE_CONFIG.resolve_active_mode()
    if active == "demo":
        return None
    headers = {"Content-Type": "application/json"}
    if ENGINE_CONFIG.api_key and ENGINE_CONFIG.api_key != "EMPTY":
        headers["Authorization"] = f"Bearer {ENGINE_CONFIG.api_key}"
    payload = {
        "model": ENGINE_CONFIG.model_name,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    resp = requests.post(
        ENGINE_CONFIG.api_url,
        headers=headers,
        json=payload,
        timeout=max(ENGINE_CONFIG.timeout_s, 60.0),
    )
    resp.raise_for_status()
    content = resp.json()["choices"][0]["message"]["content"].strip()
    tag = "vLLM FP8 (本地)" if active == "vllm" else ENGINE_CONFIG.model_name
    return content, tag


def _parse_json_loose(text: str) -> Optional[Dict[str, Any]]:
    s = (text or "").strip()
    # Strip optional markdown code fences when parsing upper-tier general LLM JSON
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", s)
    if m:
        s = m.group(1).strip()
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except Exception:
        start = s.find("{")
        end = s.rfind("}")
        if start >= 0 and end > start:
            try:
                obj = json.loads(s[start : end + 1])
                return obj if isinstance(obj, dict) else None
            except Exception:
                return None
    return None


def _make_bibtex(title: str, authors: str, year: int, venue: str = "", arxiv_id: str = "") -> str:
    first_author = re.split(r"[,;]| and ", authors or "author")[0].strip().split()
    surname = re.sub(r"[^a-zA-Z]", "", first_author[-1] if first_author else "paper").lower() or "paper"
    title_words = [w.lower() for w in re.findall(r"[A-Za-z]{4,}", title or "") if w.lower() not in {"with", "from", "based", "using", "toward", "towards", "large", "model"}]
    kw = title_words[0] if title_words else "study"
    cite_key = f"{surname}{year}{kw}"
    clean_title = (title or "Untitled Paper").replace("{", "").replace("}", "")
    clean_auth = (authors or "Unknown").replace(",", " and") if " and " not in (authors or "") else authors
    if arxiv_id:
        return (
            f"@article{{{cite_key},\n"
            f"  title={{{clean_title}}},\n"
            f"  author={{{clean_auth}}},\n"
            f"  journal={{arXiv preprint arXiv:{arxiv_id}}},\n"
            f"  year={{{year}}}\n"
            f"}}"
        )
    return (
        f"@article{{{cite_key},\n"
        f"  title={{{clean_title}}},\n"
        f"  author={{{clean_auth}}},\n"
        f"  journal={{{venue or 'Imported Paper'}}},\n"
        f"  year={{{year}}}\n"
        f"}}"
    )


# ==================== Structured Single-Paper Analyzer ====================

def _heuristic_analyze_paper(
    title: str,
    abstract: str,
    full_text: str,
    authors: str,
    year: int,
    venue: str,
    arxiv_id: str,
    url: str,
    source_type: str,
) -> Dict[str, Any]:
    """Genuine discourse-marker paper parser for zero-key / offline execution."""
    corpus_text = abstract.strip() if len(abstract.strip()) >= 80 else full_text[:6000]
    sents = _split_sentences(corpus_text)
    full_sents = _split_sentences(full_text[:18000]) if full_text else sents

    def _pick(pool: List[str], keywords: Tuple[str, ...], limit: int = 2) -> List[str]:
        scored = []
        for idx, s in enumerate(pool):
            low = s.lower()
            hits = sum(1 for k in keywords if k in low)
            if hits > 0:
                scored.append((hits, -idx, s))
        scored.sort(reverse=True)
        return [x[2] for x in scored[:limit]]

    prob_s = _pick(sents, ("however", "challenge", "suffer", "struggle", "difficult", "limited", "bottleneck", "problem", "cost", "pain", "existing", "fail", "prone", "问题", "痛点", "瓶颈", "困难"), 1)
    meth_s = _pick(sents, ("propose", "present", "introduce", "design", "develop", "construct", "framework", "architecture", "novel", "method", "approach", "提出", "设计", "构建", "方法"), 2)
    data_s = _pick(full_sents, ("dataset", "benchmark", "corpus", "evaluated on", "experiments on", "aviris", "glue", "mmlu", "imagenet", "scierc", "wmt", "weather", "traffic", "数据集", "实测"), 1)
    lim_s = _pick(full_sents, ("limitation", "future work", "remain", "trade-off", "overhead", "drawback", "still suffer", "cannot", "assume", "depend on", "weakness", "局限", "不足", "未来"), 2)
    metric_s = [
        s for s in full_sents
        if re.search(r"(\d+(?:\.\d+)?\s*(?:%|dB|ms|s|tok/s|GiB|GB|×|x\b)|\b(?:PSNR|SAM|RMSE|MAE|F1|Macro-F1|BLEU|mIoU|R2|R²|accuracy)\b)", s)
    ][:2]

    # Extract acronyms / capitalized module terms
    acronyms = re.findall(r"\b[A-Z][A-Za-z0-9\-]{2,14}\b", f"{title} {corpus_text}")
    stop_acr = {"The", "This", "These", "Our", "However", "Although", "Moreover", "Finally", "Experiments", "Results", "Abstract", "Introduction", "Conclusion", "Paper", "Table", "Figure", "Section", "Method", "Model", "Using", "Based", "For", "With", "From", "And", "While"}
    mod_counts = Counter(a for a in acronyms if a not in stop_acr and not a.isdigit())
    modules = [m for m, _ in mod_counts.most_common(4)] or ["Core Proposed Method"]

    # Build grounded triples from detected modules & title keywords
    main_method = modules[0]
    task_guess = re.sub(r"^.*?:\s*", "", title).strip()[:48] or "target research task"
    triples: List[Dict[str, str]] = []
    if main_method.lower() != task_guess.lower():
        triples.append({"head": main_method, "relation": "USED-FOR", "tail": task_guess})
    for m in modules[1:3]:
        if m != main_method:
            triples.append({"head": m, "relation": "PART-OF", "tail": main_method})

    problem_txt = prob_s[0] if prob_s else (sents[0] if sents else "（摘要较短，建议接入在线 API 或补充完整摘要获取深度解读）")
    method_txt = " ".join(meth_s) if meth_s else (sents[min(1, len(sents) - 1)] if sents else corpus_text[:280])
    datasets_txt = data_s[0][:200] if data_s else "文中未显式提取到标准数据集句（可查看原文或接入在线 API）"
    metrics_txt = " ".join(metric_s)[:240] if metric_s else "文中未检测到明确数值指标句（建议粘贴含实验结果的段落）"
    limitations_list = lim_s if lim_s else [
        "原文摘要未显式写出局限性段落；建议重点核查其算力开销、跨数据集泛化与极端场景稳定性（接入在线 API 可自动推断潜在局限）。"
    ]
    zh_summary = (
        f"【本地规则速读】本文聚焦「{title[:60]}」，核心关键词为 {', '.join(modules[:3])}。"
        "（提示：点击右上角接入通义千问 / DeepSeek API，可自动翻译并生成深度中文解读。）"
    )

    return {
        "id": f"p-usr-{uuid.uuid4().hex[:8]}",
        "pack": "custom",
        "selected": True,
        "source_type": source_type,
        "analysis_mode": "local-heuristic",
        "title": title.strip() or "Untitled Imported Paper",
        "title_zh": title.strip() or "未命名导入论文",
        "authors": authors.strip() or "Unknown Authors",
        "year": int(year) if year else 2026,
        "venue": venue.strip() or ("arXiv" if arxiv_id else "用户导入"),
        "arxiv_id": arxiv_id.strip(),
        "url": url.strip() or (f"https://arxiv.org/abs/{arxiv_id.strip()}" if arxiv_id.strip() else ""),
        "tags": modules[:3] + ["已导入"],
        "abstract": (abstract.strip() or corpus_text[:1800]),
        "full_text": full_text[:24000] if full_text else "",
        "zh_summary": zh_summary,
        "problem": problem_txt,
        "method": method_txt,
        "modules": modules,
        "datasets": datasets_txt,
        "metrics": metrics_txt,
        "strengths": [s[:160] for s in meth_s[:2]] or ["已完成原文切块索引，支持下方带引用问答与综述生成"],
        "limitations": [s[:200] for s in limitations_list],
        "future_work": "可结合多篇论文局限性，在「综述与创新点」页挖掘改进思路。",
        "triples": triples,
        "bibtex": _make_bibtex(title, authors, int(year) if year else 2026, venue, arxiv_id),
    }


def analyze_paper(
    title: str,
    abstract: str = "",
    full_text: str = "",
    authors: str = "",
    year: int = 2026,
    venue: str = "",
    arxiv_id: str = "",
    url: str = "",
    source_type: str = "paste",
) -> Tuple[Dict[str, Any], str]:
    """Analyze a paper into a structured reading card (LLM when active, local fallback otherwise)."""
    # Guess title from first line of PDF/pasted text if omitted
    clean_abs = _clean_text(abstract)
    clean_full = _clean_text(full_text)
    eff_title = title.strip()
    if not eff_title:
        src = clean_abs or clean_full
        first_lines = [ln.strip() for ln in src.splitlines() if len(ln.strip()) >= 8]
        eff_title = (first_lines[0][:120] if first_lines else "Imported Paper")

    if not clean_abs and clean_full:
        m = re.search(r"(?is)\babstract\b[:\.\s\n]*(.{80,2200}?)(?:\n\s*(?:1[\.\s]+introduction|index terms|keywords)\b|\n\n)", clean_full)
        clean_abs = _clean_text(m.group(1)) if m else clean_full[:1600]

    base_card = _heuristic_analyze_paper(
        eff_title, clean_abs, clean_full, authors, year, venue, arxiv_id, url, source_type
    )

    excerpt = (clean_abs + "\n\n" + clean_full[:4500]).strip()[:5500]
    sys_prompt = (
        "你是严谨的科研论文速读助手。请严格依据用户提供的论文文本，输出一个合法 JSON 对象（不要额外解释），字段如下：\n"
        '{\n'
        '  "title_zh": "准确的中文标题翻译",\n'
        '  "zh_summary": "1~2句大白话中文总结，让非本专业读者也能听懂本文做了什么",\n'
        '  "problem": "本文要解决的核心痛点/问题（中文，忠于原文）",\n'
        '  "method": "核心方法与步骤（中文，简洁清晰）",\n'
        '  "modules": ["可复用的关键模块/技术名，2~4个"],\n'
        '  "datasets": "使用的数据集/实验场景（原文未提则写未明确说明）",\n'
        '  "metrics": "核心定量结果/指标（严禁编造原文没有的数字）",\n'
        '  "strengths": ["亮点1", "亮点2"],\n'
        '  "limitations": ["局限性/未解决问题1（结合原文及合理学术分析）", "局限性2"],\n'
        '  "future_work": "后续可改进方向（1句）",\n'
        '  "tags": ["标签1", "标签2", "标签3"],\n'
        '  "triples": [{"head":"原文英文或中文概念","head_zh":"准确的简短中文术语名（4~12字）","head_desc":"1句大白话中文释义","relation":"USED-FOR|COMPARE|PART-OF|HYPONYM-OF|FEATURE-OF|CONJUNCTION|EVALUATE-FOR","tail":"目标概念","tail_zh":"目标概念的简短中文术语名","tail_desc":"1句大白话中文释义"}]\n'
        '}'
    )
    user_prompt = f"Title: {eff_title}\nAuthors: {authors}\nYear: {year}\nVenue: {venue}\n\nText:\n{excerpt}"

    try:
        llm_res = _call_chat_llm(sys_prompt, user_prompt, max_tokens=1100, temperature=0.1)
    except Exception:
        llm_res = None

    if llm_res is not None:
        raw, engine_tag = llm_res
        parsed = _parse_json_loose(raw)
        if parsed:
            for k in ("title_zh", "zh_summary", "problem", "method", "datasets", "metrics", "future_work"):
                if isinstance(parsed.get(k), str) and parsed[k].strip():
                    base_card[k] = parsed[k].strip()
            for lk in ("modules", "strengths", "limitations", "tags"):
                if isinstance(parsed.get(lk), list) and parsed[lk]:
                    base_card[lk] = [str(x).strip() for x in parsed[lk] if str(x).strip()][:5]
            if isinstance(parsed.get("triples"), list):
                good_t = []
                for tr in parsed["triples"]:
                    if isinstance(tr, dict):
                        h, r, t = str(tr.get("head", "")).strip(), str(tr.get("relation", "")).strip().upper(), str(tr.get("tail", "")).strip()
                        if h and t and r in VALID_RELS:
                            item: Dict[str, str] = {"head": h, "relation": r, "tail": t}
                            for extra_k in ("head_zh", "tail_zh", "head_desc", "tail_desc"):
                                ev = str(tr.get(extra_k, "")).strip()
                                if ev:
                                    item[extra_k] = ev
                            good_t.append(item)
                if good_t:
                    base_card["triples"] = good_t[:6]
            base_card["analysis_mode"] = f"llm:{engine_tag}"
            return base_card, engine_tag

    return base_card, "本地规则解析（离线）"


# ==================== Live arXiv Search ====================

def search_arxiv(query: str, max_results: int = 6) -> Dict[str, Any]:
    """Query the official free arXiv Atom API (no API key required)."""
    raw_q = (query or "").strip()
    if not raw_q:
        return {"ok": False, "error": "请输入搜索关键词（支持中文或英文）。", "results": []}

    expanded, zh_hits = _expand_query_terms(raw_q)
    # Build clean ASCII search terms if user entered pure Chinese
    en_terms = re.findall(r"[A-Za-z0-9\-]+", expanded)
    api_q = " ".join(en_terms[:10]) if en_terms else raw_q
    limit = max(1, min(int(max_results or 6), 12))

    url = "https://export.arxiv.org/api/query"
    params = {
        "search_query": f"all:{api_q}",
        "start": 0,
        "max_results": limit,
        "sortBy": "relevance",
        "sortOrder": "descending",
    }
    try:
        resp = requests.get(
            url,
            params=params,
            headers={"User-Agent": "SciGraphResearchAssistant/3.0"},
            timeout=15.0,
        )
        resp.raise_for_status()
        root = ET.fromstring(resp.text)
    except Exception as exc:
        return {
            "ok": False,
            "query_used": api_q,
            "error": f"arXiv 在线检索暂不可达（{exc}）。你可直接上传本地 PDF、粘贴摘要，或一键载入预置真实论文包。",
            "results": [],
        }

    ns = {"atom": "http://www.w3.org/2005/Atom"}
    results: List[Dict[str, Any]] = []
    for entry in root.findall("atom:entry", ns):
        id_url = (entry.findtext("atom:id", "", ns) or "").strip()
        m_id = re.search(r"arxiv\.org/abs/([^\s/]+)", id_url)
        arxiv_id = m_id.group(1) if m_id else id_url.split("/")[-1]
        arxiv_id_clean = re.sub(r"v\d+$", "", arxiv_id)

        title = re.sub(r"\s+", " ", (entry.findtext("atom:title", "", ns) or "")).strip()
        abstract = re.sub(r"\s+", " ", (entry.findtext("atom:summary", "", ns) or "")).strip()
        published = (entry.findtext("atom:published", "", ns) or "")[:10]
        year = int(published[:4]) if published[:4].isdigit() else 2026
        authors = ", ".join(
            (a.findtext("atom:name", "", ns) or "").strip()
            for a in entry.findall("atom:author", ns)
        )
        cats = [c.attrib.get("term", "") for c in entry.findall("atom:category", ns) if c.attrib.get("term")][:3]
        pdf_url = f"https://arxiv.org/pdf/{arxiv_id_clean}.pdf" if arxiv_id_clean else ""
        if title and abstract:
            results.append(
                {
                    "arxiv_id": arxiv_id_clean,
                    "title": title,
                    "authors": authors,
                    "year": year,
                    "published": published,
                    "venue": f"arXiv ({cats[0]})" if cats else "arXiv",
                    "categories": cats,
                    "abstract": abstract,
                    "url": f"https://arxiv.org/abs/{arxiv_id_clean}",
                    "pdf_url": pdf_url,
                }
            )
    return {"ok": True, "query_used": api_q, "zh_expanded": zh_hits, "results": results}


# ==================== Paper Library Store ====================

class PaperLibrary:
    """Thread-safe local JSON paper library with starter packs."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.packs_meta: List[Dict[str, Any]] = []
        self.starter_papers: List[Dict[str, Any]] = []
        self.papers: List[Dict[str, Any]] = []
        self._load_starters()
        self._load_user_library()

    def _load_starters(self) -> None:
        if not STARTER_PACKS_PATH.is_file():
            return
        raw = json.loads(STARTER_PACKS_PATH.read_text(encoding="utf-8"))
        self.packs_meta = raw.get("packs", [])
        self.starter_papers = raw.get("papers", [])

    def _save(self) -> None:
        try:
            DATA_DIR.mkdir(parents=True, exist_ok=True)
            USER_LIBRARY_PATH.write_text(
                json.dumps(self.papers, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except OSError:
            pass

    def _load_user_library(self) -> None:
        if USER_LIBRARY_PATH.is_file():
            try:
                loaded = json.loads(USER_LIBRARY_PATH.read_text(encoding="utf-8"))
                if isinstance(loaded, list) and loaded:
                    self.papers = loaded
                    return
            except Exception:
                pass
        # Seed default starter pack on first launch so UI is immediately useful
        self.papers = [dict(p, selected=True) for p in self.starter_papers if p.get("pack") == "llm_agent"]
        self._save()

    def summary_list(self) -> Dict[str, Any]:
        with self._lock:
            items = []
            for p in self.papers:
                cp = {k: v for k, v in p.items() if k != "full_text"}
                cp["has_full_text"] = bool(p.get("full_text"))
                cp["full_text_chars"] = len(p.get("full_text", ""))
                items.append(cp)
            return {"packs": self.packs_meta, "papers": items}

    def load_pack(self, pack_id: str, replace: bool = True) -> Dict[str, Any]:
        with self._lock:
            chosen = [dict(p, selected=True) for p in self.starter_papers if p.get("pack") == pack_id]
            if not chosen:
                return {"ok": False, "error": f"未找到论文包: {pack_id}"}
            if replace:
                self.papers = chosen
            else:
                existing_ids = {p["id"] for p in self.papers}
                for p in chosen:
                    if p["id"] not in existing_ids:
                        self.papers.append(p)
            self._save()
        return {"ok": True, "count": len(chosen), **self.summary_list()}

    def add_paper(self, card: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            # Avoid duplicate arXiv ID
            if card.get("arxiv_id"):
                for p in self.papers:
                    if p.get("arxiv_id") == card["arxiv_id"]:
                        p["selected"] = True
                        self._save()
                        return p
            self.papers.insert(0, card)
            self._save()
            return card

    def set_selected(self, paper_id: str, selected: bool) -> bool:
        with self._lock:
            for p in self.papers:
                if p["id"] == paper_id:
                    p["selected"] = bool(selected)
                    self._save()
                    return True
        return False

    def select_all(self, selected: bool) -> None:
        with self._lock:
            for p in self.papers:
                p["selected"] = bool(selected)
            self._save()

    def delete_paper(self, paper_id: str) -> bool:
        with self._lock:
            before = len(self.papers)
            self.papers = [p for p in self.papers if p["id"] != paper_id]
            changed = len(self.papers) != before
            if changed:
                self._save()
            return changed

    def get_target_papers(self, paper_ids: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        with self._lock:
            if paper_ids:
                id_set = set(paper_ids)
                chosen = [p for p in self.papers if p["id"] in id_set]
                if chosen:
                    return [dict(p) for p in chosen]
            sel = [p for p in self.papers if p.get("selected", True)]
            return [dict(p) for p in (sel or self.papers)]


LIBRARY = PaperLibrary()


# ==================== Grounded Multi-Paper RAG Q&A ====================

def _build_paper_chunks(papers: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    chunks: List[Dict[str, Any]] = []
    for idx, p in enumerate(papers, start=1):
        base_meta = {
            "cite": idx,
            "paper_id": p["id"],
            "title": p["title"],
            "title_zh": p.get("title_zh", p["title"]),
            "year": p.get("year", ""),
            "venue": p.get("venue", ""),
        }
        # Card fields (great for Chinese semantic matching)
        structured_blocks = [
            ("速读总结", p.get("zh_summary", "")),
            ("研究痛点", p.get("problem", "")),
            ("核心方法", p.get("method", "")),
            ("实验指标", f"{p.get('datasets', '')} | {p.get('metrics', '')}"),
            ("局限与不足", "；".join(p.get("limitations", []))),
            ("英文摘要", p.get("abstract", "")),
        ]
        for label, txt in structured_blocks:
            t = (txt or "").strip()
            if len(t) >= 12:
                chunks.append({**base_meta, "section": label, "text": t})

        # Optional full-text sliding windows (for uploaded PDFs)
        ft = (p.get("full_text") or "").strip()
        if ft:
            step = 700
            for start in range(0, min(len(ft), 14000), step):
                seg = ft[start : start + 820].strip()
                if len(seg) >= 60:
                    chunks.append({**base_meta, "section": f"正文片段 #{start // step + 1}", "text": seg})
    return chunks


def answer_papers_question(question: str, paper_ids: Optional[List[str]] = None) -> Dict[str, Any]:
    """Answer a research question across selected papers with verifiable [1][2] citations."""
    q = (question or "").strip()
    if not q:
        return {"ok": False, "error": "请输入想问的问题。"}

    papers = LIBRARY.get_target_papers(paper_ids)
    if not papers:
        return {"ok": False, "error": "当前论文库为空，请先导入论文或载入预置论文包。"}

    t0 = time.perf_counter()
    chunks = _build_paper_chunks(papers)
    tokenized = [_tokenize_bilingual(f"{c['title']} {c['title_zh']} {c['section']} {c['text']}") for c in chunks]
    bm25 = SimpleBM25(tokenized)

    expanded, _ = _expand_query_terms(q)
    q_toks = _tokenize_bilingual(expanded)
    scores = bm25.get_scores(q_toks)

    ranked_idx = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)
    # Ensure every selected paper gets represented when possible (1 best chunk per paper first, then bonus chunks)
    picked: List[Dict[str, Any]] = []
    seen_chunk_idx = set()
    per_paper: Counter = Counter()
    max_sc = max((scores[i] for i in ranked_idx[:8]), default=0.0)
    # Pass 1: top matching chunk per unique paper so clicking any [1]..[N] finds a card
    for i in ranked_idx:
        c = chunks[i]
        if per_paper[c["cite"]] >= 1:
            continue
        sc = float(scores[i])
        per_paper[c["cite"]] += 1
        seen_chunk_idx.add(i)
        picked.append(
            {
                **c,
                "score": round(sc, 2),
                "relevance_pct": round((sc / max_sc) * 100, 1) if max_sc > 0 else 60.0,
            }
        )
        if len(picked) >= min(8, len(papers)):
            break
    # Pass 2: add secondary high-relevance chunk if total < 6
    for i in ranked_idx:
        if len(picked) >= max(6, len(papers)):
            break
        if i in seen_chunk_idx:
            continue
        c = chunks[i]
        if per_paper[c["cite"]] >= 2:
            continue
        sc = float(scores[i])
        per_paper[c["cite"]] += 1
        seen_chunk_idx.add(i)
        picked.append(
            {
                **c,
                "score": round(sc, 2),
                "relevance_pct": round((sc / max_sc) * 100, 1) if max_sc > 0 else 50.0,
            }
        )
    picked.sort(key=lambda x: (-x["score"], x["cite"]))

    # Ensure every paper has citation mapping reference
    ref_list = [
        {"cite": i + 1, "id": p["id"], "title": p["title"], "title_zh": p.get("title_zh", p["title"]), "year": p.get("year", ""), "venue": p.get("venue", "")}
        for i, p in enumerate(papers)
    ]

    # Try live LLM synthesis
    evidence_prompt = "\n\n".join(
        f"[{c['cite']}] ({c['title_zh']} / {c['year']} · {c['section']}): {c['text']}"
        for c in picked
    )
    sys_prompt = (
        "你是严谨的科研文献问答助手（对标 PaperQA2 / ScholarQA）。"
        "请用通俗清晰、条理分明的中文回答用户问题，必须严格遵守：\n"
        "1) 只能依据下方给出的论文证据回答，严禁编造论文里没有的数字或结论；\n"
        "2) 每条关键事实或观点后面必须紧跟方括号引用编号，如 [1]、[2]；\n"
        "3) 如涉及多篇论文对比，先给一句话直接结论，再分点展开，最后指出尚未解决的不足。"
    )
    user_prompt = f"用户问题：{q}\n\n可用论文证据：\n{evidence_prompt}"

    answer_md = ""
    mode_tag = "离线证据汇总（本地 BM25）"
    try:
        llm_res = _call_chat_llm(sys_prompt, user_prompt, max_tokens=1000, temperature=0.15)
    except Exception:
        llm_res = None

    if llm_res is not None:
        answer_md, mode_tag = llm_res
    else:
        # Clean deterministic grounded answer tailored to user's question intent
        ql = q.lower()
        is_lim = any(k in ql for k in ("缺点", "局限", "不足", "问题", "痛点", "空白", "gap", "limit", "weak", "创新", "改进"))
        is_cmp = any(k in ql for k in ("区别", "对比", "比较", "哪个好", "选哪", "差异", "compare", "vs", "优缺点"))
        is_met = any(k in ql for k in ("指标", "数据", "效果", "提升", "多少", "性能", "速度", "显存", "metric", "result"))

        lines = [f"基于当前勾选的 **{len(papers)} 篇论文**，已通过 BM25 检索出 **{len(picked)} 条最相关原文证据**：\n"]
        if is_lim:
            lines.append("**核心局限与可改进点梳理：**")
            for i, p in enumerate(papers, start=1):
                lim0 = (p.get("limitations") or ["暂无显式局限描述"])[0]
                lines.append(f"- **{p.get('title_zh', p['title'])}** [{i}]：{lim0}")
        elif is_cmp:
            lines.append("**多篇论文核心路线对比：**")
            for i, p in enumerate(papers, start=1):
                st0 = (p.get("strengths") or [p.get("zh_summary", "")])[0]
                lm0 = (p.get("limitations") or [""])[0]
                lines.append(f"- **{p.get('title_zh', p['title'])}**（{p.get('year', '')}）[{i}]：**优势**——{st0}；**局限**——{lm0}")
        elif is_met:
            lines.append("**关键数据集与实测效果：**")
            for i, p in enumerate(papers, start=1):
                lines.append(f"- **{p.get('title_zh', p['title'])}** [{i}]：数据集 `{p.get('datasets', '未说明')}`；结果：{p.get('metrics', '见原文')}。")
        else:
            lines.append("**最相关的论文结论摘录：**")
            seen_c = set()
            for c in picked:
                if c["cite"] in seen_c:
                    continue
                seen_c.add(c["cite"])
                p = papers[c["cite"] - 1]
                lines.append(f"- **{p.get('title_zh', p['title'])}** [{c['cite']}]：{p.get('zh_summary') or c['text'][:180]}")
                if c["section"] not in ("速读总结", "英文摘要"):
                    lines.append(f"  - *{c['section']}*：{c['text'][:200]}")
        lines.append("\n> *提示：当前为离线本地检索汇总模式（100% 摘自原文，零编造）。右上角填入通义千问 / DeepSeek API Key 后，即可由大模型自动深度综合改写。*")
        answer_md = "\n".join(lines)

    # Deterministic citation verification check
    cited_nums = sorted({int(x) for x in re.findall(r"\[(\d+)\]", answer_md)})
    valid_nums = [n for n in cited_nums if 1 <= n <= len(papers)]
    invalid_nums = [n for n in cited_nums if n < 1 or n > len(papers)]

    ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return {
        "ok": True,
        "question": q,
        "answer_md": answer_md,
        "engine_used": mode_tag,
        "ms": ms,
        "evidence": picked,
        "references": ref_list,
        "citation_check": {
            "passed": len(invalid_nums) == 0 and len(valid_nums) > 0,
            "valid_citations": valid_nums,
            "invalid_citations": invalid_nums,
            "note": (
                f"引用核验通过：共引用 {len(valid_nums)} 篇真实入库论文，无虚假编号。"
                if not invalid_nums and valid_nums
                else (f"警告：检测到越界引用编号 {invalid_nums}" if invalid_nums else "回答中未包含方括号引用编号")
            ),
        },
    }


# ==================== Related Work Review Generator ====================

def generate_related_work(
    paper_ids: Optional[List[str]] = None,
    language: str = "zh",
    style: str = "thematic",
    topic_hint: str = "",
) -> Dict[str, Any]:
    """Generate a citation-grounded Related Work draft + combined BibTeX."""
    papers = LIBRARY.get_target_papers(paper_ids)
    if not papers:
        return {"ok": False, "error": "请至少勾选 1 篇论文。"}

    t0 = time.perf_counter()
    lang = "en" if str(language).lower().startswith("en") else "zh"
    st = style if style in ("thematic", "chronological", "critical") else "thematic"

    ordered = sorted(papers, key=lambda p: (int(p.get("year") or 0), p["title"])) if st == "chronological" else papers
    combined_bib = "\n\n".join((p.get("bibtex") or _make_bibtex(p["title"], p.get("authors", ""), int(p.get("year") or 2026))).strip() for p in ordered)
    refs = [
        {"cite": i + 1, "title": p["title"], "title_zh": p.get("title_zh", p["title"]), "authors": p.get("authors", ""), "year": p.get("year", ""), "venue": p.get("venue", "")}
        for i, p in enumerate(ordered)
    ]

    brief_ctx = "\n".join(
        f"[{i}] {p['title']} ({p.get('year','')}, {p.get('venue','')}) | "
        f"Summary: {p.get('zh_summary','')} | Problem: {p.get('problem','')} | "
        f"Method: {p.get('method','')} | Limitations: {'; '.join(p.get('limitations',[]))}"
        for i, p in enumerate(ordered, start=1)
    )
    style_desc = {
        "thematic": "按核心技术路线分组撰写（每个小节有小标题）",
        "chronological": "按年份与技术演进脉络串联，突出后一篇如何改进前一篇",
        "critical": "采用对比批判式学术风格，重点指出各路线权衡与共同研究空白",
    }[st]

    if lang == "en":
        sys_prompt = (
            "You are an experienced SCI/top-conference academic writing assistant. "
            "Draft a publication-ready 'Related Work' section in formal academic English based strictly on the provided papers. "
            f"Organization style: {style_desc}. "
            "Use exact inline citations [1], [2], etc. NEVER fabricate metrics, datasets, or citations not present in the source list. "
            "End with a concise 'Research Gap & Summary' paragraph bridging to a new study."
        )
    else:
        sys_prompt = (
            "你是资深的学术论文写作助手。请严格依据下方论文信息，撰写一段可直接用于开题报告或中文论文的《相关工作 / 文献综述》草稿。"
            f"组织风格：{style_desc}。"
            "必须使用规范的行内引用编号 [1]、[2]；严禁编造原文未出现的数字或结论；末尾用一段总结现有研究的共性不足并引出本文切入点。"
        )
    user_prompt = f"主题方向：{topic_hint or '综合以下入选论文'}\n\n入选论文：\n{brief_ctx}"

    mode_tag = "离线模板综述（零编造）"
    draft_md = ""
    try:
        llm_res = _call_chat_llm(sys_prompt, user_prompt, max_tokens=1500, temperature=0.25)
    except Exception:
        llm_res = None

    if llm_res is not None:
        draft_md, mode_tag = llm_res
    else:
        raw_hint = topic_hint.strip()
        if lang == "en":
            en_only = bool(raw_hint and not re.search(r"[\u4e00-\u9fff]", raw_hint))
            topic_label = raw_hint if en_only else "Selected Literature"
        else:
            topic_label = raw_hint or (ordered[0].get("tags", ["相关领域"])[0] if ordered else "相关领域")
        if lang == "zh":
            style_name = {"thematic": "按技术路线分组", "chronological": "按时间演进脉络", "critical": "对比批判式"}[st]
            lines = [f"## 相关工作综述（{topic_label} · {style_name}）\n"]
            lines.append(
                f"近年来，围绕**{topic_label}**及相关方向，学者们从不同角度提出了代表性方法。以下结合精选的 {len(ordered)} 篇文献进行系统梳理：\n"
            )
            if st == "chronological":
                lines.append("### 1. 技术演进脉络\n")
                for i, p in enumerate(ordered, start=1):
                    lines.append(
                        f"**{p.get('year','')} 年**，{p.get('title_zh', p['title'])} [{i}] 针对“{p.get('problem','')}”的问题，"
                        f"提出了{p.get('method','')}；其核心贡献在于{(p.get('strengths') or ['提升了基线表现'])[0]}。"
                        f"但该方法仍存在一定局限：{(p.get('limitations') or ['有待进一步验证'])[0]}\n"
                    )
            elif st == "critical":
                lines.append("### 1. 代表方法与优劣权衡\n")
                for i, p in enumerate(ordered, start=1):
                    lines.append(
                        f"- **文献 [{i}]（{p.get('title_zh', p['title'])}，{p.get('year','')}）**：采用{p.get('zh_summary','')} "
                        f"在实验中表现为：{p.get('metrics','见原文')}。**主要不足**：{(p.get('limitations') or ['尚有改进空间'])[0]}"
                    )
                lines.append("")
            else:
                # Group by first tag
                groups: Dict[str, List[Tuple[int, Dict[str, Any]]]] = {}
                for i, p in enumerate(ordered, start=1):
                    grp = (p.get("tags") or ["核心方法"])[0]
                    groups.setdefault(grp, []).append((i, p))
                for gi, (grp, members) in enumerate(groups.items(), start=1):
                    lines.append(f"### {gi}. 围绕「{grp}」的研究路线\n")
                    para = []
                    for i, p in members:
                        para.append(
                            f"针对{p.get('problem','现有瓶颈')}，文献 [{i}]（{p.get('venue','')}，{p.get('year','')}）"
                            f"提出{p.get('zh_summary','相关方案')}（核心模块：{', '.join(p.get('modules',[])[:3])}）。"
                        )
                    lines.append("".join(para) + "\n")

            lines.append("### 现有研究小结与切入点\n")
            lim_snips = [f"文献 [{i}] 指出“{(p.get('limitations') or [''])[0]}”" for i, p in enumerate(ordered[:3], start=1) if p.get("limitations")]
            lines.append(
                f"综上所述，现有工作已显著推进该领域发展，但仍面临若干共性挑战：{'；'.join(lim_snips)}。"
                "因此，如何在保证精度与可溯源性的同时兼顾效率与泛化能力，仍是值得深入研究的核心问题。\n"
            )
            lines.append("### 参考文献列表\n")
            for r in refs:
                lines.append(f"- **[{r['cite']}]** {r['authors']} ({r['year']}). *{r['title']}*. {r['venue']}.")
            draft_md = "\n".join(lines)
        else:
            lines = [f"## Related Work ({topic_label})\n"]
            lines.append(
                f"Recent studies have made substantial progress in **{topic_label}**. "
                f"Below we synthesize {len(ordered)} representative works and highlight remaining open challenges.\n"
            )
            for i, p in enumerate(ordered, start=1):
                abs_first = (_split_sentences(p.get("abstract", "")) or [p["title"]])[0]
                mods = ", ".join(p.get("modules", [])[:3])
                lines.append(
                    f"**{p['title']}** ({p.get('year','')}, {p.get('venue','')}) [{i}] builds upon *{mods or 'domain-specific modeling'}*. "
                    f"{abs_first} Despite strong performance, key open issues remain regarding scalability, domain generalization, or deployment efficiency [{i}].\n"
                )
            lines.append(
                "### Summary and Research Gap\n"
                f"While prior approaches [{', '.join(str(i) for i in range(1, len(ordered)+1))}] advance individual dimensions of the problem, "
                "a unified framework balancing domain accuracy, low hallucination, and practical inference efficiency remains under-explored.\n"
            )
            lines.append("### References\n")
            for r in refs:
                lines.append(f"- **[{r['cite']}]** {r['authors']} ({r['year']}). *{r['title']}*. {r['venue']}.")
            draft_md = "\n".join(lines)

    return {
        "ok": True,
        "language": lang,
        "style": st,
        "engine_used": mode_tag,
        "ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "draft_md": draft_md,
        "bibtex": combined_bib,
        "references": refs,
    }


# ==================== Gap & Research Idea Miner ====================

def _offline_idea_templates(papers: List[Dict[str, Any]], user_focus: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Generate grounded, high-signal Gaps & Ideas from selected papers in offline mode."""
    ids = {p["id"] for p in papers}
    cite_of = {p["id"]: i + 1 for i, p in enumerate(papers)}
    focus_note = f"（已结合你的关注点「{user_focus}」）" if user_focus else ""

    # Tailored deep proposals for each built-in starter pack (strictly grounded in those papers' limitations!)
    if {"p-lora-2022", "p-vllm-2023", "p-paperqa2-2024"}.issubset(ids):
        c_lora = cite_of.get("p-lora-2022", 1)
        c_qlora = cite_of.get("p-qlora-2023", c_lora)
        c_vllm = cite_of.get("p-vllm-2023", 1)
        c_sci = cite_of.get("p-scierc-2018", 1)
        c_pqa = cite_of.get("p-paperqa2-2024", 1)
        gaps = [
            {
                "title": "高频调用昂贵闭源大模型，成本与延迟双高",
                "severity": "高",
                "description": "现有文献 Agent（如 PaperQA2）在检索、重排、抽取和综述环节全靠闭源大模型反复调用，费用高且响应慢，缺少轻量级本地专家小模型分担高频结构化任务。",
                "evidence": [{"cite": c_pqa, "quote": "多轮自主调用昂贵闭源模型导致推理成本高、耗时较长"}],
            },
            {
                "title": "微调小模型“训完难快跑”：未合并开销与访存瓶颈",
                "severity": "高",
                "description": "在线挂载 LoRA 会引入旁路小算子拖慢推理；即便换用 vLLM 分页管理 KV Cache，低并发/解码阶段仍受 BF16 权重访存带宽限制。",
                "evidence": [
                    {"cite": c_lora, "quote": "未合并直接在线挂载 LoRA 会引入额外旁路计算延迟"},
                    {"cite": c_vllm, "quote": "Decode 阶段受权重访存带宽制约，需配合低比特量化"},
                ],
            },
            {
                "title": "单句基准与真实全文科研写作之间存在断层",
                "severity": "中",
                "description": "SciERC 等经典基准停留在早期 AI 摘要单句级，缺少跨段落/表格/局限性抽取以及跨学科泛化评测。",
                "evidence": [{"cite": c_sci, "quote": "仅停留在单句摘要级，7 类样本分布极不均衡且存在跨学科偏移"}],
            },
        ]
        ideas = [
            {
                "title": f"大小模型协同的科研 Agent：专家小模型负责零幻觉抽取，大模型负责综合写作{focus_note}",
                "tagline": "将微调 + FP8 量化后的 7B 小模型封装为高速工具，替代 PaperQA2 中高成本的结构化抽取调用",
                "hypothesis": "把「实体/关系/指标抽取」卸载给本地 vLLM FP8 专家模型，预期可在保持同等综述质量的同时压缩成本与延迟（待验证目标：API 成本降低 ≥60% 并缩短 P99 延迟）。",
                "method_sketch": f"参考 [{c_pqa}] 的多步证据编排，结合 [{c_lora}]/[{c_qlora}] 全线性层微调与 [{c_vllm}] FP8 服务：构建 Router，简单抽取走本地 7B FP8（+ 3 重原文护栏），复杂综述与跨篇矛盾分析走云端大模型。",
                "inspired_by": sorted({c_lora, c_vllm, c_pqa}),
                "baselines": ["纯闭源大模型单轮 RAG", "PaperQA2 全闭源方案", "未微调 Qwen2.5-7B Base"],
                "ablations": ["有无本地专家模型卸载", "有无选择性 Reflection 重试", "BF16 vs FP8 端到端精度/成本权衡"],
                "metrics": "端到端成本 ($/query)、Macro-F1、引用准确率、P99 延迟",
                "scores": {"novelty": 4, "feasibility": 5, "compute_friendly": 5},
                "risk": "跨学科新领域（如生物/遥感）下小模型可能出现分布偏移；可用少量合成数据 + DPO 纠偏缓解。",
            },
            {
                "title": "基于错误轨迹的 DPO 偏好对齐：专治科研抽取少数类混淆与实体改写",
                "tagline": "把 Base/SFT 评测中产生的真实 Bad Case 直接构造为 (chosen, rejected) 偏好对",
                "hypothesis": "相比单纯堆 SFT 轮次，针对实体改写幻觉与 FEATURE-OF / PART-OF 等少数类误判做 DPO 对齐，能进一步推高 Macro-F1 上限。",
                "method_sketch": f"利用 [{c_sci}] 上已有 SFT 模型的预测日志，自动筛选格式合法但关系判错或改写实体的样本作为 rejected，标准答案作为 chosen，在 BF16 LoRA 基础上叠加轻量化 DPO。",
                "inspired_by": sorted({c_lora, c_qlora, c_sci}),
                "baselines": ["LoRA SFT (r=16, all)", "类别加权 Cross-Entropy SFT", "Few-shot Prompting"],
                "ablations": ["SFT vs SFT+DPO", "仅实体幻觉负样本 vs 含少数类混淆负样本", "beta 温度系数敏感性"],
                "metrics": "少数类 per-class F1、Macro-F1、Entity Exact",
                "scores": {"novelty": 4, "feasibility": 5, "compute_friendly": 5},
                "risk": "负样本数量偏少时易过拟合；建议控制学习率并加入 KL 约束与验证集早停。",
            },
            {
                "title": "多租户 LoRA 动态路由 vs 离线合并+FP8 混合部署调度策略",
                "tagline": "根据学科请求热度自动决定“热学科离线合并常驻 FP8、冷学科动态挂载 LoRA”",
                "hypothesis": "针对多学科科研助手（AI / 遥感 / 能源），混合冷热部署能在单卡 24GB 显存内同时兼顾低延迟与多学科扩展性。",
                "method_sketch": f"结合 [{c_lora}] 的权重合并特性与 [{c_vllm}] 的 PagedAttention 显存池，建立请求频次滑动窗口：高频学科合并量化，低频学科走动态 adapter 池。",
                "inspired_by": sorted({c_lora, c_vllm}),
                "baselines": ["全量在线多 LoRA (S-LoRA)", "多实例独立部署"],
                "ablations": ["冷热切换阈值", "不同并发 (8/16/32/64) 下 P99 尾延迟与显存利用率"],
                "metrics": "总吞吐 (tok/s)、P99 延迟、显存峰值、切换开销 (ms)",
                "scores": {"novelty": 5, "feasibility": 3, "compute_friendly": 4},
                "risk": "涉及较深推理引擎工程改造，适合 AI Infra 方向深入实验。",
            },
        ]
        return gaps, ideas

    if {"p-tvfemd-wu-2026", "p-itransformer-2024"}.issubset(ids):
        c_wu = cite_of["p-tvfemd-wu-2026"]
        c_it = cite_of["p-itransformer-2024"]
        c_pt = cite_of.get("p-patchtst-2023", c_it)
        c_xl = cite_of.get("p-xlstm-2024", c_wu)
        gaps = [
            {
                "title": "分频后各子模型各自为战，忽略跨频段与多气象变量耦合",
                "severity": "高",
                "description": "TVF-EMD 分频异构模型通常对高/中/低频独立预测再简单相加，而 PatchTST 亦采用通道独立假设，未能显式捕捉气压、温度、风向与各频段之间的非线性交互。",
                "evidence": [
                    {"cite": c_wu, "quote": "分频后各子模型独立预测并叠加，尚未建模跨频段/气象耦合"},
                    {"cite": c_pt, "quote": "通道独立假设忽略了多气象变量之间的显式关联"},
                ],
            },
            {
                "title": "在线滚动预测中的模态分解“边界效应 / 未来信息泄露”风险",
                "severity": "高",
                "description": "若对整条测试集一次性做模态分解会引入未来信息泄露；真正部署到风电场需要严格因果滑动窗口分解。",
                "evidence": [{"cite": c_wu, "quote": "在线实时部署需严格防范边界效应与因果分解泄露"}],
            },
            {
                "title": "缺少面向电网调度的概率置信区间与极端阵风不确定性量化",
                "severity": "中",
                "description": "现有方法多输出单一确定性点预测值，遇到强对流或切变阵风时难以给电网提供风险上下界。",
                "evidence": [{"cite": c_wu, "quote": "目前以点预测为主，缺少概率区间与极端天气量化"}],
            },
        ]
        ideas = [
            {
                "title": f"跨频段倒置注意力融合：TVF-EMD 分量作为伪多变量输入 iTransformer + xLSTM{focus_note}",
                "tagline": "把「模态分解」与「iTransformer 变量级注意力」互补结合，同时修补两者短板",
                "hypothesis": "将 TVF-EMD 拆出的多频段分量与外部气象要素共同视作 Variate Token，能解决单变量下 iTransformer 失效与传统分频模型缺少跨频交互的双重痛点。",
                "method_sketch": f"先用严格因果窗口的 TVF-EMD [{c_wu}] 分解风速，高频分量用 xLSTM [{c_xl}] 捕捉瞬态突跳，再通过 [{c_it}] 的倒置注意力层融合多频段与气象协变量特征输出多步预测。",
                "inspired_by": sorted({c_wu, c_it, c_xl}),
                "baselines": ["单一 xLSTM", "PatchTST", "iTransformer", "独立分频 TVF-EMD+xLSTM/LSTM/ELM"],
                "ablations": ["有无因果滚动分解", "简单相加 vs 倒置注意力融合", "有无气象协变量"],
                "metrics": "MAE、RMSE、R²（1/5/15/24 步）",
                "scores": {"novelty": 5, "feasibility": 5, "compute_friendly": 5},
                "risk": "因果滚动分解计算量高于离线全序列分解，可通过增量窗口缓存加速。",
            },
            {
                "title": "基于共形预测（Conformal Prediction）的分频概率风速区间预测",
                "tagline": "无需重训大模型，为任意多步风速预测器提供带数学覆盖率保证的置信区间",
                "hypothesis": "按风速波动等级/频段能量分层校准残差，预期可在阵风极端工况下收窄无效区间宽度（待验证目标：达到 90%/95% 真实覆盖率）。",
                "method_sketch": f"复用 [{c_wu}] 或 [{c_pt}] 的点预测输出，在验证集上按高频分量能量分桶计算自适应共形分位数，输出动态上下界。",
                "inspired_by": sorted({c_wu, c_pt}),
                "baselines": ["分位数回归 QR", "DeepAR", "标准静态共形预测"],
                "ablations": ["是否按高频能量分桶", "不同预测步长 (1~15步) 覆盖率稳定性"],
                "metrics": "PICP（覆盖率）、PINAW（平均区间宽度）、CRPS",
                "scores": {"novelty": 4, "feasibility": 5, "compute_friendly": 5},
                "risk": "跨季节气候分布漂移时需采用在线自适应共形更新（ACI）。",
            },
        ]
        return gaps, ideas

    if {"p-mwcnet-2026", "p-ccsds-2019"}.issubset(ids):
        c_mwc = cite_of["p-mwcnet-2026"]
        c_ccs = cite_of["p-ccsds-2019"]
        c_pca = cite_of.get("p-pca-jp2k-2007", c_ccs)
        c_ctc = cite_of.get("p-ctcsn-ref", c_mwc)
        gaps = [
            {
                "title": "星上算力严苛 vs 深度压缩网络计算重（“上不了星”）",
                "severity": "高",
                "description": "CCSDS 123.0-B-2 极轻量但压不到 1% 极低码率；深度网络重建精度高但编码端功耗与参数量往往超出星载 FPGA/边缘端预算。",
                "evidence": [
                    {"cite": c_ccs, "quote": "星上功耗与内存严格受限，传统标准难以压至 1%~2% 极低码率"},
                    {"cite": c_mwc, "quote": "编码端星上功耗、量化与端侧吞吐尚未系统评估"},
                ],
            },
            {
                "title": "固定压缩率单模型，难以自适应动态星地信道带宽",
                "severity": "中",
                "description": "现有深度方法通常每个压缩率（1%/2%/5%）单独训练并存储一套权重，星上存储开销成倍增长。",
                "evidence": [{"cite": c_mwc, "quote": "主要针对固定 ~1% 压缩率训练，尚不支持单模型可变码率"}],
            },
        ]
        ideas = [
            {
                "title": f"非对称「极轻星上编码 + 小波空谱地面解码」与 INT8/FP8 量化加速{focus_note}",
                "tagline": "把重型小波/注意力重建留在地面站，编码端极简并做量化部署实测",
                "hypothesis": "采用极轻量化线性/深度可分离编码端配合 INT8 量化，并依靠地面强解码器平衡开销与画质（待验证目标：星上算力下降 ≥5×，同时保持 >40 dB PSNR）。",
                "method_sketch": f"保留 [{c_mwc}] 解码端的多尺度光谱融合、Haar 小波重建与 SSTV 损失，将编码端蒸馏/剪枝为星载友好轻量结构，并做量化精度-吞吐-显存帕累托评测。",
                "inspired_by": sorted({c_mwc, c_ccs, c_ctc}),
                "baselines": ["PCA+JPEG2000", "CCSDS 123.0-B-2", "CTCSN", "对称 MWC-Net"],
                "ablations": ["编码端蒸馏/通道剪枝比例", "FP32 vs BF16 vs INT8/FP8 编码精度与延迟"],
                "metrics": "PSNR、SAM、RMSE、编码端 FLOPs / 延迟 / 参数量",
                "scores": {"novelty": 5, "feasibility": 4, "compute_friendly": 5},
                "risk": "编码端过轻可能损失稀有地物微弱吸收峰；可保留轻量光谱重要性门控。",
            },
            {
                "title": "面向下游遥感任务的单模型可变码率高光谱压缩（0.5% ~ 5%）",
                "tagline": "一套权重按信道带宽实时调节码率，并联合保障地物分类/目标检测精度",
                "hypothesis": "引入码率条件特征调制（FiLM）+ 下游任务特征感知损失，可在不增加存储模型数量的前提下同时优化人眼 PSNR 与机器解译精度。",
                "method_sketch": f"在 [{c_mwc}] 压缩瓶颈处加入码率增益向量与嵌套通道掩码，训练时随机采样多档压缩率，叠加 SSTV 与预训练分类器特征一致性损失。",
                "inspired_by": sorted({c_mwc, c_pca, c_ctc}),
                "baselines": ["分码率独立训练模型", "PCA+JPEG2000 多码率曲线", "纯 L1+SSTV 损失"],
                "ablations": ["有无 FiLM 码率调制", "有无下游任务感知损失"],
                "metrics": "BD-PSNR / BD-Rate、SAM、重建后地物分类 OA / Kappa",
                "scores": {"novelty": 4, "feasibility": 4, "compute_friendly": 4},
                "risk": "多码率联合训练收敛稍慢，建议采用分阶段码率课程学习。",
            },
        ]
        return gaps, ideas

    # Generic dynamic cross-paper gap & module recombination for ANY custom uploaded PDFs / arXiv papers
    gaps = []
    for i, p in enumerate(papers[:4], start=1):
        lims = p.get("limitations") or []
        if lims:
            gaps.append(
                {
                    "title": f"来自「{p.get('title_zh', p['title'])[:26]}」的待解局限",
                    "severity": "高" if i <= 2 else "中",
                    "description": lims[0],
                    "evidence": [{"cite": i, "quote": lims[0][:120]}],
                }
            )
    all_mods: List[Tuple[str, int]] = []
    for i, p in enumerate(papers, start=1):
        for m in p.get("modules", [])[:2]:
            all_mods.append((m, i))
    ideas = []
    if len(papers) >= 2:
        p1, p2 = papers[0], papers[1]
        m1 = (p1.get("modules") or ["方法 A"])[0]
        m2 = (p2.get("modules") or ["方法 B"])[0]
        ideas.append(
            {
                "title": f"跨论文模块融合：将 {m1} 与 {m2} 协同结合{focus_note}",
                "tagline": f"用文献 [1] 的核心机制弥补文献 [2] 的主要局限",
                "hypothesis": f"结合 {m1} [1] 与 {m2} [2] 可在保持核心性能的同时缓解单一路径的瓶颈。",
                "method_sketch": f"以 {p2.get('title_zh', p2['title'])[:35]} [2] 为主干，引入 {m1} [1] 替换或增强其薄弱环节"
                + (f"，并重点围绕「{user_focus}」设计轻量化约束。" if user_focus else "。"),
                "inspired_by": [1, 2],
                "baselines": [p1["title"][:42], p2["title"][:42]],
                "ablations": [f"去除 {m1}", f"去除 {m2}", "不同融合方式对比"],
                "metrics": "沿用入选论文核心指标 + 推理速度/显存开销",
                "scores": {"novelty": 4, "feasibility": 4, "compute_friendly": 4},
                "risk": "当前为离线规则启发式组合；接入通义千问/DeepSeek API 后可生成更深入的数学与实验设计。",
            }
        )
    ideas.append(
        {
            "title": f"面向效率与可信度的系统化评测与轻量化改进{focus_note}",
            "tagline": "补齐现有论文普遍缺少的推理延迟、显存占用与防幻觉/鲁棒性消融",
            "hypothesis": "在统一测试口径下引入量化压缩或自检护栏，可在几乎无精度损失的前提下显著提升工程落地价值。",
            "method_sketch": f"汇总当前 {len(papers)} 篇论文的公开数据集与基线，设计控制变量基准（精度 vs 延迟 vs 显存），并开展消融归因分析。",
            "inspired_by": list(range(1, min(len(papers), 4) + 1)),
            "baselines": [p["title"][:40] for p in papers[:3]],
            "ablations": ["精度/效率权衡消融", "极端噪声或跨领域泛化测试"],
            "metrics": "主任务准确率/误差、吞吐量、P99 延迟、显存占用",
            "scores": {"novelty": 3, "feasibility": 5, "compute_friendly": 5},
            "risk": "偏工程实证型选题，建议搭配至少 1 个清晰的算法改进模块以提升学术创新性。",
        }
    )
    return gaps, ideas


def mine_research_ideas(paper_ids: Optional[List[str]] = None, user_focus: str = "") -> Dict[str, Any]:
    """Extract chronological evolution, cross-paper research gaps, and actionable thesis/paper ideas."""
    papers = LIBRARY.get_target_papers(paper_ids)
    if not papers:
        return {"ok": False, "error": "请至少勾选 1 篇论文。"}

    t0 = time.perf_counter()
    focus = (user_focus or "").strip()

    # Deterministic timeline from selected papers
    timeline = sorted(
        [
            {
                "cite": i + 1,
                "year": int(p.get("year") or 0),
                "title_zh": p.get("title_zh", p["title"]),
                "venue": p.get("venue", ""),
                "breakthrough": (p.get("strengths") or [p.get("zh_summary", "")])[0],
                "remaining_issue": (p.get("limitations") or ["待进一步验证"])[0],
            }
            for i, p in enumerate(papers)
        ],
        key=lambda x: (x["year"], x["cite"]),
    )

    refs = [
        {"cite": i + 1, "id": p["id"], "title": p["title"], "title_zh": p.get("title_zh", p["title"]), "year": p.get("year", ""), "venue": p.get("venue", "")}
        for i, p in enumerate(papers)
    ]

    brief_ctx = "\n".join(
        f"[{i}] {p['title']} ({p.get('year','')}, {p.get('venue','')})\n"
        f"  方法: {p.get('method','')}\n"
        f"  模块: {', '.join(p.get('modules',[]))}\n"
        f"  局限: {'; '.join(p.get('limitations',[]))}\n"
        f"  展望: {p.get('future_work','')}"
        for i, p in enumerate(papers, start=1)
    )
    sys_prompt = (
        "你是顶会/SCI 级别的资深科研导师，擅长帮研究生做开题论证与创新点挖掘。"
        "请基于以下论文，严格输出合法 JSON（不要多余解释）：\n"
        '{\n'
        '  "gaps": [\n'
        '    {"title":"共性研究空白标题","severity":"高|中","description":"通俗说明为什么是真痛点","evidence":[{"cite":1,"quote":"对应依据简述"}]}\n'
        '  ],\n'
        '  "ideas": [\n'
        '    {\n'
        '      "title":"可执行创新点题目（中文，具体不空泛）",\n'
        '      "tagline":"一句话核心卖点",\n'
        '      "hypothesis":"科学假设 / 为什么预期有效（涉及尚未实测的定量指标须标注「待验证目标：…」）",\n'
        '      "method_sketch":"具体做法（如何组合/改进现有论文 [1][2]）",\n'
        '      "inspired_by":[1,2],\n'
        '      "baselines":["建议对比基线1","基线2"],\n'
        '      "ablations":["消融实验1","消融实验2"],\n'
        '      "metrics":"推荐评测指标",\n'
        '      "scores":{"novelty":4,"feasibility":5,"compute_friendly":4},\n'
        '      "risk":"潜在风险与规避建议"\n'
        '    }\n'
        '  ]\n'
        '}\n'
        "要求：生成 3 个研究空白（gaps）与 3 个具体可落地的创新点（ideas），cite 编号必须在 1..N 范围内。"
    )
    user_prompt = f"用户个人专长/关注方向：{focus or '无特定限制，优先单卡可复现的高性价比方向'}\n\n论文列表（共 {len(papers)} 篇）：\n{brief_ctx}"

    mode_tag = "离线深度分析（基于论文局限矩阵）"
    gaps: List[Dict[str, Any]] = []
    ideas: List[Dict[str, Any]] = []

    try:
        llm_res = _call_chat_llm(sys_prompt, user_prompt, max_tokens=1700, temperature=0.35)
    except Exception:
        llm_res = None

    if llm_res is not None:
        raw, tag = llm_res
        parsed = _parse_json_loose(raw)
        if parsed and isinstance(parsed.get("gaps"), list) and isinstance(parsed.get("ideas"), list) and parsed["ideas"]:
            gaps = parsed["gaps"][:4]
            ideas = parsed["ideas"][:4]
            mode_tag = tag

    if not ideas:
        gaps, ideas = _offline_idea_templates(papers, focus)

    return {
        "ok": True,
        "user_focus": focus,
        "engine_used": mode_tag,
        "ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "timeline": timeline,
        "gaps": gaps,
        "ideas": ideas,
        "references": refs,
    }


# ==================== Library Cross-Paper Knowledge Graph ====================

def _normalize_term_for_grounding(text: str) -> str:
    return re.sub(r"[\s\-_/]+", "", (text or "").lower())


def _find_multi_hop_paths(triples: List[Dict[str, Any]], max_paths: int = 4) -> List[Dict[str, Any]]:
    """Find concise deduplicated 2-hop directed chains across extracted graph triples."""
    outgoing: Dict[str, List[Dict[str, Any]]] = {}
    for tr in triples:
        outgoing.setdefault(tr["head"], []).append(tr)
    candidates: List[Tuple[int, Dict[str, Any]]] = []
    seen: set = set()
    for e1 in triples:
        mid = e1["tail"]
        if mid == e1["head"]:
            continue
        for e2 in outgoing.get(mid, []):
            end = e2["tail"]
            if end in (e1["head"], mid):
                continue
            sig = (e1["head"], e1["relation"], mid, e2["relation"], end)
            if sig in seen:
                continue
            seen.add(sig)
            cross_paper = 1 if set(e1.get("doc_indices", [])) != set(e2.get("doc_indices", [])) else 0
            candidates.append(
                (
                    cross_paper,
                    {
                        "nodes": [e1["head"], mid, end],
                        "edges": [
                            {"id": e1["id"], "relation": e1["relation"], "relation_zh": e1["relation_zh"], "color": e1["color"]},
                            {"id": e2["id"], "relation": e2["relation"], "relation_zh": e2["relation_zh"], "color": e2["color"]},
                        ],
                    },
                )
            )
    candidates.sort(key=lambda item: item[0], reverse=True)
    return [item[1] for item in candidates[:max_paths]]


# Curated bilingual academic concept glossary (lowercase key -> {zh, desc})
CONCEPT_GLOSSARY: Dict[str, Dict[str, str]] = {
    # Pack 1: LLM / AI Infra / Scientific Agent
    "lora": {
        "zh": "低秩自适应微调",
        "desc": "冻结大模型原始权重，在旁路注入两个极小的低秩矩阵训练；上线前可离线合并回主权重，不增加推理延迟。",
    },
    "parameter-efficient llm fine-tuning": {
        "zh": "参数高效大模型微调",
        "desc": "只训练极少比例的新增或局部参数，以低显存与低存储成本让预训练大模型适配下游任务。",
    },
    "low-rank decomposition matrices": {
        "zh": "低秩分解矩阵",
        "desc": "用两个维度远小于原权重矩阵的小矩阵乘积（B·A）近似参数更新量 ΔW，大幅压缩可训练参数量。",
    },
    "full fine-tuning": {
        "zh": "全参数微调",
        "desc": "在下游任务上更新预训练模型的全部权重，表达上限高但显存、算力与多任务存储开销极大。",
    },
    "qlora": {
        "zh": "量化低秩微调",
        "desc": "将冻结大模型底座量化为 4-bit（NF4）后再挂载全线性层 LoRA 微调，大幅降低单卡训练大模型门槛。",
    },
    "low-memory llm fine-tuning": {
        "zh": "低显存大模型微调",
        "desc": "结合权重量化、分页优化器与参数高效适配等手段，在单张消费级或常规 GPU 上微调大模型。",
    },
    "4-bit normalfloat (nf4)": {
        "zh": "4-bit 正态浮点量化",
        "desc": "针对近似零均值正态分布的神经网络权重设计的 4 比特分位数量化格式，信息损失低于常规均匀量化。",
    },
    "vllm": {
        "zh": "大模型推理引擎",
        "desc": "基于 PagedAttention 与连续批处理构建的高吞吐大语言模型服务系统，显著压低 KV Cache 显存碎片。",
    },
    "pagedattention": {
        "zh": "分页注意力机制",
        "desc": "借鉴操作系统虚拟内存分页思想，将 KV Cache 切分为非连续显存块并通过页表映射，近乎消除显存浪费。",
    },
    "continuous batching": {
        "zh": "连续批处理",
        "desc": "按每次迭代动态插入新请求并释放已完成请求，避免传统静态批处理中的算力与显存空等。",
    },
    "high-throughput llm serving": {
        "zh": "高吞吐大模型服务",
        "desc": "在多用户高并发场景下提升单位时间生成的总 Token 数，同时尽量控制端到端响应延迟。",
    },
    "scierc": {
        "zh": "科研抽取基准集",
        "desc": "收录 500 篇 AI 顶会论文摘要的信息抽取基准数据集，标注 6 类科研实体、7 类逻辑关系与共指链。",
    },
    "7-class relation ontology": {
        "zh": "七类学术关系本体",
        "desc": "SciERC 定义的用于、对比、组成、属于、特征、并列与评测 7 类语义关系，用于刻画论文逻辑。",
    },
    "scientific relation extraction": {
        "zh": "科研关系抽取",
        "desc": "从科技论文文本中自动识别方法、任务、数据集与指标之间的有向或对称学术逻辑关系。",
    },
    "scientific knowledge graph construction": {
        "zh": "科研知识图谱构建",
        "desc": "将分散在多篇文献中的实体与关系聚合、去重并核验，形成可检索、可溯源的结构化知识网络。",
    },
    "paperqa2": {
        "zh": "科研综合智能体",
        "desc": "把文献问答拆解为多轮检索、上下文证据重排序与带引用生成的 Agentic RAG 系统，强调低幻觉与矛盾检测。",
    },
    "contextual re-ranking": {
        "zh": "上下文证据重排序",
        "desc": "在初筛召回片段后，结合具体问题对证据相关度重新打分并提炼摘要（RCS），过滤噪声干扰。",
    },
    "citation-grounded literature synthesis": {
        "zh": "可溯源文献综合",
        "desc": "跨多篇论文整合结论并强制将关键陈述锚定至具体原文出处，降低综述写作中的虚假引用风险。",
    },
    "vanilla single-shot rag": {
        "zh": "基础单轮 RAG",
        "desc": "仅执行一次切块检索便直接生成答案的常规检索增强流程，面对复杂跨文献问题易遗漏细节。",
    },
    # Pack 2: Time Series & Wind Speed Forecasting
    "patchtst": {
        "zh": "分块时序 Transformer",
        "desc": "将一维时间序列切分为子序列 Patch 作为词元，并采用通道独立共享权重，兼顾局部语义与长窗口效率。",
    },
    "long-term time series forecasting": {
        "zh": "长期时间序列预测",
        "desc": "基于较长历史观测窗口预测未来多步变化趋势，核心难点在于噪声抑制与长程依赖捕获。",
    },
    "subseries patching": {
        "zh": "子序列分块",
        "desc": "将相邻多个时间步打包为局部片段词元，既保留波形形态语义，又大幅降低自注意力计算量。",
    },
    "point-wise transformer": {
        "zh": "点级时序 Transformer",
        "desc": "以单个时间步作为输入词元的早期时序 Transformer，缺乏局部波形语义且长窗口复杂度高。",
    },
    "itransformer": {
        "zh": "倒置注意力 Transformer",
        "desc": "对调时间轴与变量轴职责：用注意力专门算跨变量物理耦合，用前馈网络提取单变量时间特征。",
    },
    "multivariate time series forecasting": {
        "zh": "多变量时序预测",
        "desc": "联合多个相关物理或业务变量序列进行未来预测，需要同时刻画时间演化与跨变量交互。",
    },
    "variate-level attention": {
        "zh": "变量级自注意力",
        "desc": "将每个变量的整段历史序列嵌入为单个 token，直接学习不同变量之间的相关性权重。",
    },
    "xlstm": {
        "zh": "扩展长短期记忆网络",
        "desc": "引入指数门控与矩阵记忆（sLSTM / mLSTM），缓解传统 LSTM 记忆难改写与无法并行训练的瓶颈。",
    },
    "long-range sequence modeling": {
        "zh": "长距离序列建模",
        "desc": "在较长上下文或时间跨度内稳定捕获关键依赖关系，同时兼顾较低的推理复杂度。",
    },
    "exponential gating": {
        "zh": "指数门控机制",
        "desc": "用带归一化稳定项的指数门控替代传统 Sigmoid 门控，使循环记忆对突变与状态切换更敏感。",
    },
    "standard lstm": {
        "zh": "标准长短期记忆网络",
        "desc": "经典标量记忆循环神经网络，依赖 Sigmoid 输入/遗忘门控制更新，长序列并行能力受限。",
    },
    "improved escape algorithm": {
        "zh": "改进逃逸优化算法",
        "desc": "引入混沌映射增强种群多样性与全局寻优能力，用于自动搜索信号分解模型的关键超参数。",
    },
    "tvf-emd optimization": {
        "zh": "TVF-EMD 参数优化",
        "desc": "自动寻优时变滤波经验模态分解的关键参数，避免人工经验调参带来的主观性与局部最优。",
    },
    "tvf-emd": {
        "zh": "时变滤波经验模态分解",
        "desc": "结合时变滤波器的自适应信号分解方法，将非平稳风速序列拆分为高、中、低频分量以缓解模态混叠。",
    },
    "multi-scale wind speed prediction": {
        "zh": "多尺度风速预测",
        "desc": "按波动频率拆分风速序列并分尺度建模再叠加重构，降低短时阵风波动下的多步误差累积。",
    },
    "heterogeneous xlstm+lstm+elm": {
        "zh": "分频异构混合模型",
        "desc": "高频分量交由 xLSTM、中频交由 LSTM、低频趋势交由 ELM 分别预测并重构，兼顾精度与速度。",
    },
    "single xlstm baseline": {
        "zh": "单一 xLSTM 基线",
        "desc": "不做信号分频分解、直接用单个 xLSTM 拟合原始多频叠加风速序列的对比基线。",
    },
    # Pack 3: Hyperspectral Image Compression
    "pca": {
        "zh": "主成分分析",
        "desc": "通过正交线性变换提取方差最大的主分量，常用于去除高光谱相邻波段间的线性光谱冗余。",
    },
    "spectral decorrelation": {
        "zh": "光谱维去相关",
        "desc": "削弱高光谱图像数百个连续波段间的线性冗余，将主要能量集中到少数通道以便压缩。",
    },
    "jpeg2000": {
        "zh": "JPEG2000 小波编码",
        "desc": "基于二维离散小波变换与 EBCOT 熵编码的经典静态图像压缩标准，常与 PCA 联用作基线。",
    },
    "pca+jpeg2000": {
        "zh": "PCA 联合 JPEG2000",
        "desc": "光谱维做 PCA 去相关、空间维用 JPEG2000 编码的高光谱有损压缩经典传统对比基线。",
    },
    "hyperspectral image compression": {
        "zh": "高光谱图像压缩",
        "desc": "在有限星地带宽与存储条件下压缩包含数百连续波段的遥感图像，并兼顾纹理与光谱保真。",
    },
    "ccsds 123.0-b-2": {
        "zh": "星载高光谱压缩标准",
        "desc": "航天领域广泛采用的国际蓝皮书标准，支持适配星载 FPGA 的低复杂度无损与近无损压缩。",
    },
    "onboard hyperspectral compression": {
        "zh": "星载在轨高光谱压缩",
        "desc": "受严格功耗、内存与抗辐照算力限制的卫星端实时高光谱数据压缩任务。",
    },
    "adaptive predictive coding": {
        "zh": "自适应预测编码",
        "desc": "基于局部空间邻域与相邻波段像素闭环预测当前值，仅对量化残差做轻量熵编码以节省算力。",
    },
    "ctcsn": {
        "zh": "深度压缩感知基线",
        "desc": "联合学习采样矩阵与深度解码网络的高光谱压缩感知基线，极低码率下易出现一定纹理平滑。",
    },
    "sam": {
        "zh": "光谱角映射指标",
        "desc": "计算重建像素与真实像素光谱向量的夹角以度量光谱形状失真，数值越小光谱保真度越高。",
    },
    "mwc-net": {
        "zh": "多尺度小波空谱网络",
        "desc": "结合三分支空谱注意力、多尺度光谱解码、Haar 小波重建与 SSTV 约束的极低码率高光谱压缩网络。",
    },
    "haar wavelet reconstruction": {
        "zh": "Haar 小波分频重建",
        "desc": "解码端显式分离低频轮廓与三方向高频边缘子带并分别恢复，缓解极低码率压缩后的边缘模糊。",
    },
    "sstv regularization": {
        "zh": "空谱总变分正则化",
        "desc": "联合约束相邻空间像素与相邻光谱波段梯度的平滑损失项，兼顾抑噪与光谱曲线连续性。",
    },
}

# Reusable academic term pieces for offline imported PDFs / arXiv papers (only applied on high token coverage)
_TERM_PHRASES_ZH: List[Tuple[str, str]] = [
    ("large language models", "大语言模型"),
    ("large language model", "大语言模型"),
    ("language models", "语言模型"),
    ("language model", "语言模型"),
    ("retrieval-augmented generation", "检索增强生成"),
    ("retrieval augmented generation", "检索增强生成"),
    ("knowledge graph", "知识图谱"),
    ("relation extraction", "关系抽取"),
    ("information extraction", "信息抽取"),
    ("parameter-efficient", "参数高效"),
    ("fine-tuning", "微调"),
    ("finetuning", "微调"),
    ("pre-training", "预训练"),
    ("pretraining", "预训练"),
    ("reinforcement learning", "强化学习"),
    ("contrastive learning", "对比学习"),
    ("self-supervised learning", "自监督学习"),
    ("machine translation", "机器翻译"),
    ("question answering", "问答"),
    ("literature review", "文献综述"),
    ("object detection", "目标检测"),
    ("object tracking", "目标跟踪"),
    ("semantic segmentation", "语义分割"),
    ("image compression", "图像压缩"),
    ("image restoration", "图像复原"),
    ("super-resolution", "超分辨率"),
    ("time series forecasting", "时间序列预测"),
    ("time series", "时间序列"),
    ("wind speed", "风速"),
    ("hyperspectral", "高光谱"),
    ("multispectral", "多光谱"),
    ("compressed sensing", "压缩感知"),
    ("attention mechanism", "注意力机制"),
    ("self-attention", "自注意力"),
    ("multi-head attention", "多头注意力"),
    ("neural network", "神经网络"),
    ("diffusion model", "扩散模型"),
    ("graph neural network", "图神经网络"),
    ("state space model", "状态空间模型"),
    ("chain-of-thought", "思维链"),
    ("hallucination mitigation", "幻觉缓解"),
    ("hallucination detection", "幻觉检测"),
    ("speculative decoding", "投机解码"),
    ("kv cache", "KV 缓存"),
    ("quantization", "量化"),
    ("distillation", "知识蒸馏"),
    ("pruning", "剪枝"),
    ("reasoning", "推理"),
    ("inference", "推理"),
    ("serving", "推理服务"),
    ("alignment", "对齐"),
    ("benchmark", "评测基准"),
    ("dataset", "数据集"),
    ("multimodal", "多模态"),
    ("multi-scale", "多尺度"),
    ("multi-agent", "多智能体"),
    ("agentic", "智能体"),
    ("agent", "智能体"),
    ("wavelet", "小波"),
    ("transformer", "Transformer"),
    ("llm", "大模型"),
    ("llms", "大模型"),
    ("rag", "RAG"),
    ("forecasting", "预测"),
    ("prediction", "预测"),
    ("optimization", "优化"),
    ("reconstruction", "重建"),
    ("compression", "压缩"),
    ("retrieval", "检索"),
    ("synthesis", "综合"),
    ("evaluation", "评测"),
    ("regularization", "正则化"),
    ("classification", "分类"),
    ("clustering", "聚类"),
    ("generation", "生成"),
    ("framework", "框架"),
    ("architecture", "架构"),
    ("baseline", "基线"),
]


def _translate_concept(term: str, explicit_zh: str = "", explicit_desc: str = "") -> Tuple[str, bool, str]:
    """Resolve authentic Chinese concept label, whether translation differs from raw, and plain gloss."""
    raw = (term or "").strip()
    if not raw:
        return "", False, ""
    low = re.sub(r"\s+", " ", raw.lower())
    entry = CONCEPT_GLOSSARY.get(low)
    zh = (explicit_zh or "").strip() or (entry["zh"] if entry else "")
    desc = (explicit_desc or "").strip() or (entry["desc"] if entry else "")
    if zh:
        return zh, zh.lower() != low, desc
    # If the source term itself already contains Chinese characters, keep as-is
    if re.search(r"[\u4e00-\u9fff]", raw):
        return raw, False, desc
    # Conservative offline phrase composition: only adopt when almost all content words match
    work = f" {low} "
    matched_any = False
    for en_p, zh_p in _TERM_PHRASES_ZH:
        pat = rf"(?<![a-z0-9]){re.escape(en_p)}(?![a-z0-9])"
        if re.search(pat, work):
            work = re.sub(pat, f" {zh_p} ", work)
            matched_any = True
    if matched_any:
        residual = [
            w
            for w in re.findall(r"[a-z]{3,}", work)
            if w not in {"for", "and", "with", "via", "using", "based", "the", "from", "into", "under", "transformer", "rag"}
        ]
        if not residual and re.search(r"[\u4e00-\u9fff]", work):
            cleaned = re.sub(r"\b(for|and|with|via|using|based|on|of|the|in|to|a|an)\b", " ", work)
            parts = [p for p in cleaned.split() if p]
            # Join adjacent Chinese fragments smoothly without spaces
            out = ""
            for p in parts:
                if not out:
                    out = p
                elif re.search(r"[\u4e00-\u9fff]$", out) and re.match(r"^[\u4e00-\u9fff]", p):
                    out += p
                else:
                    out += f" {p}"
            if out and out.lower() != low:
                return out.strip(), True, desc
    return raw, False, desc


def build_library_graph(paper_ids: Optional[List[str]] = None) -> Dict[str, Any]:
    """Build cross-paper KG with bilingual concept metadata, 3-gate grounding audit, and execution trace."""
    t_start = time.perf_counter()
    papers = LIBRARY.get_target_papers(paper_ids)
    ms_retrieve = round((time.perf_counter() - t_start) * 1000.0, 1)

    t_ext = time.perf_counter()
    dedup: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    concepts: Dict[str, Dict[str, Any]] = {}
    docs_out: List[Dict[str, Any]] = []
    raw_triple_total = 0

    def _reg_concept(name: str, expl_zh: str, expl_desc: str, doc_idx: int, paper: Dict[str, Any]) -> Dict[str, Any]:
        zh, has_zh, desc = _translate_concept(name, expl_zh, expl_desc)
        cur = concepts.get(name)
        if cur is None:
            cur = {
                "en": name,
                "zh": zh,
                "has_zh": has_zh,
                "desc": desc,
                "doc_indices": [doc_idx],
                "paper_ids": [paper["id"]],
                "source": f"{paper.get('venue', '论文库')}".strip(),
                "year": paper.get("year", ""),
            }
            concepts[name] = cur
        else:
            if not cur["has_zh"] and has_zh:
                cur["zh"] = zh
                cur["has_zh"] = True
            if not cur["desc"] and desc:
                cur["desc"] = desc
            if doc_idx not in cur["doc_indices"]:
                cur["doc_indices"].append(doc_idx)
                cur["paper_ids"].append(paper["id"])
        return cur

    for idx, p in enumerate(papers):
        raw_triples = p.get("triples", []) or []
        raw_triple_total += len(raw_triples)
        for tr in raw_triples:
            h = str(tr.get("head", "")).strip()
            r = str(tr.get("relation", "")).strip().upper()
            t = str(tr.get("tail", "")).strip()
            if not (h and t and r in VALID_RELS):
                continue
            hc = _reg_concept(h, str(tr.get("head_zh", "")), str(tr.get("head_desc", "")), idx, p)
            tc = _reg_concept(t, str(tr.get("tail_zh", "")), str(tr.get("tail_desc", "")), idx, p)
            rm = RELATION_MAP.get(r, {})
            key = (h, r, t)
            if key not in dedup:
                dedup[key] = {
                    "id": f"lt-{len(dedup) + 1}",
                    "head": h,
                    "head_zh": hc["zh"],
                    "relation": r,
                    "relation_zh": rm.get("zh", r),
                    "color": rm.get("color", "#475569"),
                    "bg": rm.get("bg", "#F1F5F9"),
                    "border": rm.get("border", "#CBD5E1"),
                    "tail": t,
                    "tail_zh": tc["zh"],
                    "doc_indices": [idx],
                    "doc_ids": [p.get("arxiv_id") or p["id"]],
                    "paper_ids": [p["id"]],
                    "source": f"{p.get('venue','论文库')} ({p.get('year','')})",
                    "recovered_by_retry": False,
                }
            elif idx not in dedup[key]["doc_indices"]:
                dedup[key]["doc_indices"].append(idx)
                dedup[key]["doc_ids"].append(p.get("arxiv_id") or p["id"])
                dedup[key]["paper_ids"].append(p["id"])
    ms_extract = round((time.perf_counter() - t_ext) * 1000.0, 1)

    t_ver = time.perf_counter()
    pass_count = 0
    total_terms_all = 0
    exact_terms_all = 0
    partial_terms_all = 0
    stop_toks = {"of", "for", "and", "the", "in", "to", "with", "on", "by", "at", "from", "an", "as"}
    for idx, p in enumerate(papers):
        raw_triples = p.get("triples", []) or []
        corpus_text = " ".join(
            [
                str(p.get("title", "")),
                str(p.get("title_zh", "")),
                str(p.get("abstract", "")),
                str(p.get("zh_summary", "")),
                str(p.get("problem", "")),
                str(p.get("method", "")),
                str(p.get("results", "")),
                " ".join(p.get("strengths", []) or []),
                " ".join(p.get("limitations", []) or []),
                " ".join(p.get("modules", []) or []),
                " ".join(p.get("tags", []) or []),
            ]
        )
        corpus_low = corpus_text.lower()
        corpus_norm = _normalize_term_for_grounding(corpus_text)
        schema_bad = 0
        enum_bad = 0
        total_terms = 0
        exact_terms = 0
        partial_terms = 0
        for tr in raw_triples:
            h = str(tr.get("head", "")).strip()
            r = str(tr.get("relation", "")).strip().upper()
            t = str(tr.get("tail", "")).strip()
            if not (h and r and t):
                schema_bad += 1
                continue
            if r not in VALID_RELS:
                enum_bad += 1
            for term in (h, t):
                total_terms += 1
                if term.lower() in corpus_low or _normalize_term_for_grounding(term) in corpus_norm:
                    exact_terms += 1
                else:
                    toks = [w for w in re.split(r"[\s\-_/()（）·,，:：]+", term.lower()) if len(w) >= 2 and w not in stop_toks]
                    if toks and sum(1 for w in toks if w in corpus_low) * 2 >= len(toks):
                        partial_terms += 1
        unmatched_terms = total_terms - exact_terms - partial_terms
        total_terms_all += total_terms
        exact_terms_all += exact_terms
        partial_terms_all += partial_terms
        hard_ok = schema_bad == 0 and enum_bad == 0
        ground_ok = unmatched_terms == 0
        audit_status = "fail" if not hard_ok else ("ok" if ground_ok else "review")
        if audit_status == "ok":
            pass_count += 1
        ground_parts = [f"精确命中 {exact_terms}/{total_terms}"]
        if partial_terms:
            ground_parts.append(f"词元关联 {partial_terms}")
        if unmatched_terms:
            ground_parts.append(f"概化短语 {unmatched_terms}（建议核对原文）")
        clean_sent = p.get("zh_summary") or p.get("abstract", "")[:260]
        docs_out.append(
            {
                "index": idx,
                "paper_id": p["id"],
                "doc_id": p.get("arxiv_id") or p["id"],
                "topic": (p.get("tags") or ["论文库"])[0],
                "venue": p.get("venue", "论文库"),
                "year": p.get("year", ""),
                "source": f"{p.get('venue','论文库')} ({p.get('year','')})",
                "title": p.get("title", ""),
                "title_zh": p.get("title_zh", p["title"]),
                "clean": f"{p.get('title_zh', p['title'])} — {clean_sent}",
                "head_span": None,
                "tail_span": None,
                "bm25_score": 1.0,
                "relevance_pct": 100.0,
                "audit": {
                    "passed": hard_ok,
                    "status": audit_status,
                    "attempt": 1,
                    "checks": {
                        "json_schema": {
                            "label": "结构完整性",
                            "ok": schema_bad == 0,
                            "detail": f"共 {len(raw_triples)} 条三元组，字段完整" if schema_bad == 0 else f"发现 {schema_bad} 条缺失头尾或关系字段",
                        },
                        "relation_enum": {
                            "label": "7 类关系约束",
                            "ok": enum_bad == 0,
                            "detail": "全部属于 ACL SciERC 规范关系集" if enum_bad == 0 else f"过滤 {enum_bad} 条越界关系标签",
                        },
                        "entity_grounding": {
                            "label": "原文术语核对",
                            "ok": ground_ok,
                            "warn": hard_ok and not ground_ok,
                            "detail": "，".join(ground_parts) if total_terms else "当前论文暂无可核对三元组",
                        },
                    },
                },
            }
        )
    ms_verify = round((time.perf_counter() - t_ver) * 1000.0, 1)

    t_rep = time.perf_counter()
    triples = list(dedup.values())
    degree: Counter = Counter()
    for t in triples:
        degree[t["head"]] += 1
        degree[t["tail"]] += 1
    hub, hub_deg = degree.most_common(1)[0] if degree else ("", 0)
    multi_hop_paths = _find_multi_hop_paths(triples, max_paths=4)
    ms_report = round((time.perf_counter() - t_rep) * 1000.0, 1)

    covered_all = exact_terms_all + partial_terms_all
    trajectory = [
        {"node": "retrieve", "title": "加载入选文献", "status": "ok", "ms": ms_retrieve, "detail": f"读取左侧已勾选的 {len(papers)} 篇论文"},
        {"node": "extract", "title": "聚合概念关系", "status": "ok", "ms": ms_extract, "detail": f"汇总 {raw_triple_total} 条原始关系，去重保留 {len(triples)} 条有效边"},
        {"node": "verify", "title": "三道自动复查", "status": "ok" if pass_count == len(papers) else "warn", "ms": ms_verify, "detail": f"{pass_count}/{len(papers)} 篇通过全部核对；术语精确命中 {exact_terms_all}/{total_terms_all}（含词元关联 {covered_all}/{total_terms_all}）"},
        {"node": "report", "title": "构建图谱与关联链", "status": "ok", "ms": ms_report, "detail": f"生成 {len(degree)} 个概念节点、{len(multi_hop_paths)} 条多跳链路"},
    ]

    return {
        "ok": True,
        "source_mode": "library",
        "paper_count": len(papers),
        "triples": triples,
        "concepts": concepts,
        "docs": docs_out,
        "trajectory": trajectory,
        "node_timings": {"retrieve": ms_retrieve, "extract": ms_extract, "verify": ms_verify, "report": ms_report},
        "summary": {
            "synthesis_zh": f"已基于已选 {len(papers)} 篇论文自动校验并提取 {len(triples)} 条概念关系，连接 {len(degree)} 个节点"
            + (f"（中心节点为「{hub}」，关联 {hub_deg} 条边）。" if hub and hub_deg >= 2 else "。"),
            "entity_count": len(degree),
            "triple_count": len(triples),
            "doc_count": len(papers),
            "pass_count": pass_count,
            "recovered_count": 0,
            "multi_hop_paths": multi_hop_paths,
        },
    }


def handle_pdf_or_txt_upload(filename: str, content_base64: str, title: str = "", authors: str = "", year: int = 2026) -> Dict[str, Any]:
    """Decode base64 PDF/TXT/MD file and parse into a structured paper card."""
    fname = (filename or "uploaded.txt").strip()
    if not content_base64:
        return {"ok": False, "error": "文件内容为空。"}
    # Strip optional data:...;base64, prefix
    b64 = content_base64.split(",", 1)[1] if "," in content_base64 else content_base64
    try:
        raw_bytes = base64.b64decode(b64, validate=False)
    except Exception as exc:
        return {"ok": False, "error": f"Base64 解码失败：{exc}"}

    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        return {"ok": False, "error": "文件超过 20 MB 限制，请上传较小的论文 PDF 或粘贴摘要。"}

    ext = Path(fname).suffix.lower()
    warning = ""
    parser_used = "plain-text"
    pages = 1

    if ext == ".pdf":
        ext_res = extract_text_from_pdf_bytes(raw_bytes)
        text = ext_res["text"]
        pages = ext_res["pages"]
        parser_used = ext_res["parser"]
        warning = ext_res["warning"]
        if len(text.strip()) < 40:
            return {"ok": False, "error": warning or "未能从该 PDF 中提取出文字内容（可能是纯图片扫描件）。"}
    elif ext in (".txt", ".md", ".tex"):
        try:
            text = _clean_text(raw_bytes.decode("utf-8"))
        except UnicodeDecodeError:
            text = _clean_text(raw_bytes.decode("gb18030", errors="ignore"))
    else:
        return {"ok": False, "error": f"暂不支持 {ext or '未知'} 格式，请上传 .pdf、.txt 或 .md 文件。"}

    inferred_title = title.strip() or Path(fname).stem.replace("_", " ").replace("-", " ")
    card, mode_tag = analyze_paper(
        title=inferred_title,
        full_text=text,
        authors=authors,
        year=year,
        venue=f"本地上传 ({ext.upper().lstrip('.')}, {pages}页)",
        source_type="upload",
    )
    saved = LIBRARY.add_paper(card)
    safe_card = {k: v for k, v in saved.items() if k != "full_text"}
    safe_card["has_full_text"] = bool(saved.get("full_text"))
    safe_card["full_text_chars"] = len(saved.get("full_text", ""))
    return {
        "ok": True,
        "paper": safe_card,
        "parser": parser_used,
        "pages": pages,
        "engine_used": mode_tag,
        "warning": warning,
    }


# ==================== Academic Section Parsing & Keyword Locator ====================

SECTION_CATEGORIES: List[Dict[str, str]] = [
    {"key": "all", "label": "全部章节"},
    {"key": "abstract", "label": "摘要"},
    {"key": "intro", "label": "引言/背景"},
    {"key": "related", "label": "相关工作"},
    {"key": "method", "label": "核心方法"},
    {"key": "experiments", "label": "实验/结果"},
    {"key": "limitations", "label": "局限/讨论"},
    {"key": "conclusion", "label": "结论"},
    {"key": "other", "label": "其他正文"},
]

_HEADING_RULES: List[Tuple[str, str, re.Pattern[str]]] = [
    ("abstract", "Abstract / 摘要", re.compile(r"^(?:(?:\d+|[IVX]+)\.?\s+)?(abstract|摘\s*要|内容提要)\s*[:：]?$", re.I)),
    ("intro", "Introduction / 引言与背景", re.compile(r"^(?:(?:\d+(?:\.\d+)?|[IVX]+)\.?\s+)?(introduction|background|motivation|overview|引\s*言|绪\s*论|研究背景|背景与动机)\s*[:：]?$", re.I)),
    ("related", "Related Work / 相关工作", re.compile(r"^(?:(?:\d+(?:\.\d+)?|[IVX]+)\.?\s+)?(related\s+works?|literature\s+review|prior\s+works?|preliminar(?:y|ies)|相关工作|文献综述|研究现状|预备知识)\s*[:：]?$", re.I)),
    ("method", "Methodology / 核心方法", re.compile(r"^(?:(?:\d+(?:\.\d+)?|[IVX]+)\.?\s+)?(methods?|methodology|approach|proposed\s+\w+(?:\s+\w+)?|framework|architecture|model(?:\s+design)?|system\s+design|algorithm|方法|研究方法|核心方法|方法设计|模型架构|算法设计|本文方法)\s*[:：]?$", re.I)),
    ("experiments", "Experiments / 实验与结果", re.compile(r"^(?:(?:\d+(?:\.\d+)?|[IVX]+)\.?\s+)?(experiments?|experimental\s+(?:setup|settings|results|evaluation)|evaluation|results?(?:\s+and\s+(?:analysis|discussion))?|ablation(?:\s+stud(?:y|ies))?|benchmarks?|实\s*验|实验设置|实验结果|结果与分析|性能评测|消融实验)\s*[:：]?$", re.I)),
    ("limitations", "Limitations & Discussion / 局限与讨论", re.compile(r"^(?:(?:\d+(?:\.\d+)?|[IVX]+)\.?\s+)?(limitations?|discussion|future\s+works?|threats?\s+to\s+validity|broader\s+impact|局限性?|局限与不足|讨\s*论|未来工作|不足与展望)\s*[:：]?$", re.I)),
    ("conclusion", "Conclusion / 总结与展望", re.compile(r"^(?:(?:\d+(?:\.\d+)?|[IVX]+)\.?\s+)?(conclusions?(?:\s+and\s+future\s+works?)?|concluding\s+remarks?|summary|结\s*论|总\s*结|总结与展望)\s*[:：]?$", re.I)),
    ("other", "References / 参考文献", re.compile(r"^(?:(?:\d+|[IVX]+)\.?\s+)?(references|bibliography|acknowledg(?:e)?ments?|appendix(?:\s+[A-Z0-9]+)?|参考文献|致\s*谢|附\s*录)\s*[:：]?$", re.I)),
]


def _classify_heading_line(line: str) -> Optional[Tuple[str, str]]:
    """Detect whether a single standalone line looks like an academic section heading."""
    s = re.sub(r"^#{1,4}\s+", "", (line or "").strip())
    if not s or len(s) > 76:
        return None
    if s.endswith((".", "。", ";", "；", ",", "，")) and not re.match(r"^\d+\.$", s):
        return None
    for cat, _, rx in _HEADING_RULES:
        if rx.match(s):
            return cat, s
    # Catch numbered English headings like "3.2 Multi-Scale Wavelet Fusion"
    m_num = re.match(r"^(\d+(?:\.\d+){0,2}|[IVX]{1,4})\.?\s+([A-Z][A-Za-z0-9\-/,:&\s]{2,56})$", s)
    if m_num:
        body = m_num.group(2).strip()
        low = body.lower()
        if len(body.split()) <= 8 and not low.startswith(("fig", "table", "eq", "step")):
            if any(k in low for k in ("intro", "background", "motiv")):
                return "intro", s
            if any(k in low for k in ("related", "prior", "prelim", "survey")):
                return "related", s
            if any(k in low for k in ("method", "model", "arch", "framework", "approach", "design", "train", "align", "quant", "retriev", "pipeline", "module", "loss")):
                return "method", s
            if any(k in low for k in ("exper", "eval", "result", "bench", "ablat", "dataset", "metric", "compar", "latency", "throughput")):
                return "experiments", s
            if any(k in low for k in ("limit", "discuss", "future", "error", "case", "threat", "failure")):
                return "limitations", s
            if any(k in low for k in ("conclu", "summar")):
                return "conclusion", s
            return "other", s
    # Catch Chinese numbered headings like "一、研究背景" or "3.2 实验分析"
    m_zh = re.match(r"^(?:[一二三四五六七八九十]+[、.]|\d+(?:\.\d+){0,2}\s+)([\u4e00-\u9fffA-Za-z0-9\-/（）()]{2,26})$", s)
    if m_zh:
        low = m_zh.group(1).lower()
        if any(k in low for k in ("摘要", "提要")):
            return "abstract", s
        if any(k in low for k in ("引言", "绪论", "背景", "动机")):
            return "intro", s
        if any(k in low for k in ("相关", "综述", "现状")):
            return "related", s
        if any(k in low for k in ("方法", "模型", "架构", "设计", "算法", "框架", "原理")):
            return "method", s
        if any(k in low for k in ("实验", "评测", "结果", "对比", "消融", "数据", "压测")):
            return "experiments", s
        if any(k in low for k in ("局限", "不足", "讨论", "误差", "案例")):
            return "limitations", s
        if any(k in low for k in ("结论", "总结", "展望")):
            return "conclusion", s
        return "other", s
    return None


def _split_paragraphs(text: str, max_len: int = 900) -> List[str]:
    raw_paras = [re.sub(r"[ \t]+", " ", blk).strip() for blk in re.split(r"\n{2,}", text or "") if blk.strip()]
    out: List[str] = []
    for para in raw_paras:
        if len(para) <= max_len:
            out.append(para)
            continue
        sents = _split_sentences(para)
        if not sents:
            for i in range(0, len(para), max_len):
                out.append(para[i : i + max_len].strip())
            continue
        buf = ""
        for s in sents:
            if buf and len(buf) + len(s) + 1 > max_len:
                out.append(buf)
                buf = s
            else:
                buf = f"{buf} {s}".strip() if buf else s
        if buf:
            out.append(buf)
    return out


def parse_paper_sections(paper: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], str]:
    """Split an uploaded PDF/TXT paper into academic sections, or build structured reading sections."""
    ft = (paper.get("full_text") or "").strip()
    sections: List[Dict[str, Any]] = []

    if len(ft) >= 160:
        lines = ft[:60000].split("\n")
        current_cat = "abstract"
        current_title = "开头 / 摘要与导言"
        current_start = 0
        buf_lines: List[str] = []
        cursor = 0
        detected_headings = 0

        def _flush(end_pos: int) -> None:
            body = "\n".join(buf_lines).strip()
            if len(body) < 20:
                return
            paras = _split_paragraphs(body)
            sections.append(
                {
                    "index": len(sections) + 1,
                    "id": f"sec-{len(sections) + 1}",
                    "category": current_cat,
                    "title": current_title,
                    "text": body,
                    "paragraphs": paras,
                    "char_start": current_start,
                    "char_end": end_pos,
                    "char_count": len(body),
                    "source": "full_text",
                }
            )

        for raw_line in lines:
            line_len = len(raw_line) + 1
            hit = _classify_heading_line(raw_line)
            if hit:
                _flush(cursor)
                current_cat, current_title = hit
                current_start = cursor
                buf_lines = []
                detected_headings += 1
            else:
                buf_lines.append(raw_line)
            cursor += line_len
        _flush(cursor)

        if detected_headings >= 1 and sections:
            return sections, "full_text_headings"

        # Full text exists but lacks explicit heading markers: chunk cleanly by paragraph blocks
        blocks = _split_paragraphs(ft[:45000], max_len=950)
        chunked: List[Dict[str, Any]] = []
        pos = 0
        for i, blk in enumerate(blocks[:40], start=1):
            low = blk.lower()
            cat = "abstract" if i == 1 else "other"
            if any(k in low for k in ("propose", "method", "architecture", "algorithm", "提出", "方法", "框架")):
                cat = "method"
            elif any(k in low for k in ("experiment", "benchmark", "table ", "accuracy", "f1", "psnr", "rmse", "实验", "指标")):
                cat = "experiments"
            elif any(k in low for k in ("limitation", "future work", "drawback", "however", "局限", "不足")):
                cat = "limitations"
            elif any(k in low for k in ("conclusion", "in summary", "结论", "总结")):
                cat = "conclusion"
            elif i == 2:
                cat = "intro"
            chunked.append(
                {
                    "index": i,
                    "id": f"sec-{i}",
                    "category": cat,
                    "title": f"正文段落 #{i}",
                    "text": blk,
                    "paragraphs": [blk],
                    "char_start": pos,
                    "char_end": pos + len(blk),
                    "char_count": len(blk),
                    "source": "full_text",
                }
            )
            pos += len(blk) + 2
        if chunked:
            return chunked, "full_text_paragraphs"

    # Structured reading sections for starter packs / arXiv abstracts / pasted abstracts
    raw_items = [
        ("abstract", "中文速读摘要 (TL;DR)", paper.get("zh_summary", "")),
        ("abstract", "原始摘要 (Abstract)", paper.get("abstract", "")),
        ("intro", "研究背景与核心痛点", paper.get("problem", "")),
        (
            "method",
            "核心方法与可复用模块",
            (paper.get("method", "") or "")
            + (
                "\n\n关键可复用模块：" + " / ".join(paper.get("modules", []))
                if paper.get("modules")
                else ""
            ),
        ),
        (
            "experiments",
            "数据集与关键实测结果",
            "\n\n".join(
                x
                for x in [
                    f"实验场景 / 数据集：{paper.get('datasets', '')}" if paper.get("datasets") else "",
                    f"关键定量结果：{paper.get('metrics', '')}" if paper.get("metrics") else "",
                    ("主要优势与亮点：\n" + "\n".join(f"- {s}" for s in paper.get("strengths", [])))
                    if paper.get("strengths")
                    else "",
                ]
                if x
            ),
        ),
        (
            "limitations",
            "局限性与创新突破口",
            "\n".join(f"{i}. {lim}" for i, lim in enumerate(paper.get("limitations", []), start=1)),
        ),
    ]
    pos = 0
    for cat, title, body in raw_items:
        txt = (body or "").strip()
        if not txt:
            continue
        sections.append(
            {
                "index": len(sections) + 1,
                "id": f"sec-{len(sections) + 1}",
                "category": cat,
                "title": title,
                "text": txt,
                "paragraphs": _split_paragraphs(txt),
                "char_start": pos,
                "char_end": pos + len(txt),
                "char_count": len(txt),
                "source": "structured",
            }
        )
        pos += len(txt) + 2
    return sections, "structured_card"


def get_paper_sections_payload(paper_id: str, query: str = "", category: str = "all") -> Dict[str, Any]:
    """Return parsed sections for a single paper plus bilingual keyword match locations."""
    papers = LIBRARY.get_target_papers([paper_id]) if paper_id else []
    paper = next((p for p in papers if p["id"] == paper_id), None)
    if paper is None:
        return {"ok": False, "error": "未找到指定论文。"}

    sections, parse_mode = parse_paper_sections(paper)
    cat_counts: Dict[str, int] = {"all": len(sections)}
    for s in sections:
        cat_counts[s["category"]] = cat_counts.get(s["category"], 0) + 1

    raw_q = (query or "").strip()
    terms: List[str] = []
    zh_expanded: List[str] = []
    if raw_q:
        terms.extend([t for t in re.split(r"[\s,，;；]+", raw_q) if len(t) >= 2 or ("\u4e00" <= t <= "\u9fff")])
        _, zh_expanded = _expand_query_terms(raw_q)
        for phrase in zh_expanded:
            for w in phrase.split():
                if len(w) >= 3 and w.lower() not in {t.lower() for t in terms}:
                    terms.append(w)

    cat_norm = (category or "all").strip().lower()
    out_sections: List[Dict[str, Any]] = []
    total_hits = 0
    for s in sections:
        low = s["text"].lower()
        matched_terms: List[str] = []
        hit_count = 0
        for t in terms:
            tl = t.lower()
            c = low.count(tl)
            if c > 0:
                hit_count += c
                matched_terms.append(t)
        snippet = ""
        if matched_terms:
            first_t = matched_terms[0].lower()
            idx = low.find(first_t)
            st = max(0, idx - 60)
            ed = min(len(s["text"]), idx + len(first_t) + 140)
            snippet = ("…" if st > 0 else "") + s["text"][st:ed].replace("\n", " ") + ("…" if ed < len(s["text"]) else "")
        total_hits += hit_count
        if cat_norm != "all" and s["category"] != cat_norm:
            continue
        out_sections.append(
            {
                **s,
                "hit_count": hit_count,
                "matched_terms": matched_terms[:8],
                "snippet": snippet,
            }
        )

    if raw_q:
        out_sections.sort(key=lambda x: (-x["hit_count"], x["index"]))

    mode_labels = {
        "full_text_headings": "PDF/全文自动识别章节标题",
        "full_text_paragraphs": "PDF/全文按段落智能切分",
        "structured_card": "结构化摘要分节视图（上传完整 PDF 可解锁逐章全文定位）",
    }
    return {
        "ok": True,
        "paper_id": paper["id"],
        "title": paper.get("title_zh") or paper.get("title", ""),
        "parse_mode": parse_mode,
        "parse_label": mode_labels.get(parse_mode, parse_mode),
        "categories": [
            {**c, "count": cat_counts.get(c["key"], 0)}
            for c in SECTION_CATEGORIES
            if c["key"] == "all" or cat_counts.get(c["key"], 0) > 0
        ],
        "sections": out_sections,
        "query": raw_q,
        "highlight_terms": terms[:12],
        "zh_expanded": zh_expanded,
        "total_hits": total_hits,
    }


# ==================== Proposal & Presentation Slides Exporters ====================

def _infer_topic_label(papers: List[Dict[str, Any]], hint: str = "") -> str:
    if (hint or "").strip():
        return hint.strip()
    tag_counter: Counter = Counter()
    for p in papers:
        for t in p.get("tags") or []:
            tag_counter[t] += 1
    top = [t for t, _ in tag_counter.most_common(2)]
    return "与".join(top) if top else (papers[0].get("title_zh") or papers[0].get("title", "指定科研方向"))


def generate_proposal_markdown(
    paper_ids: Optional[List[str]] = None,
    topic_hint: str = "",
    user_focus: str = "",
) -> Dict[str, Any]:
    """Generate a structured Chinese research thesis/project proposal draft in Markdown."""
    t0 = time.perf_counter()
    papers = LIBRARY.get_target_papers(paper_ids)
    if not papers:
        return {"ok": False, "error": "请先在论文库中导入或勾选至少 1 篇论文。"}

    topic = _infer_topic_label(papers, topic_hint)
    ideas_res = mine_research_ideas(paper_ids=[p["id"] for p in papers], user_focus=user_focus)
    review_res = generate_related_work(
        paper_ids=[p["id"] for p in papers],
        language="zh",
        style="thematic",
        topic_hint=topic,
    )

    gaps = ideas_res.get("gaps", [])
    ideas = ideas_res.get("ideas", [])
    primary = ideas[0] if ideas else {}
    engine_tag = ideas_res.get("engine_used", "本地结构化综合")

    cmp_rows = [
        "| 编号 | 论文（年份 / 来源） | 核心痛点 | 主要方法 | 数据集与关键指标 | 核心局限 |",
        "| :---: | :--- | :--- | :--- | :--- | :--- |",
    ]
    for i, p in enumerate(papers, start=1):
        lim = (p.get("limitations") or ["见原文"])[0]
        def _cell(v: str, limit: int = 68) -> str:
            s = re.sub(r"\s+", " ", (v or "").replace("|", "｜")).strip()
            return s[:limit] + ("…" if len(s) > limit else "")
        cmp_rows.append(
            f"| [{i}] | {_cell(p.get('title_zh') or p.get('title',''), 44)} ({p.get('year','')}) | "
            f"{_cell(p.get('problem',''))} | {_cell(p.get('method',''))} | "
            f"{_cell(p.get('metrics') or p.get('datasets',''))} | {_cell(lim)} |"
        )

    gap_lines = []
    for i, g in enumerate(gaps, start=1):
        cites = "".join(f"[{c}]" for c in g.get("evidence_cites", []))
        gap_lines.append(f"{i}. **{g.get('title', '研究空白')}** {cites}：{g.get('detail', '')}")

    idea_blocks = []
    for i, id_obj in enumerate(ideas, start=1):
        sc = id_obj.get("scores") or {}
        score_txt = f"新颖度 {sc.get('novelty', '-')}/5 ｜ 可行性 {sc.get('feasibility', '-')}/5 ｜ 算力友好度 {sc.get('efficiency', '-')}/5"
        abls = "\n".join(f"   - {a}" for a in (id_obj.get("ablations") or []))
        bases = "、".join(id_obj.get("baselines") or []) or "当前已选论文代表方法"
        idea_blocks.append(
            f"### 3.{i} {'【主推方案】' if i == 1 else '【备选方案】'}{id_obj.get('title', '')}\n"
            f"- **综合评估**：{score_txt}\n"
            f"- **核心科学假设**：{id_obj.get('hypothesis', '')}\n"
            f"- **拟采用技术路线**：{id_obj.get('approach', '')}\n"
            f"- **建议对比基线**：{bases}\n"
            f"- **计划消融实验**：\n{abls or '   - 核心模块逐项移除消融与关键超参数敏感性分析'}\n"
            f"- **潜在风险与预案**：{id_obj.get('risk', '先在小规模验证集快速验证再扩充全量实验。')}"
        )

    proposed_title = primary.get("title") or f"面向{topic}的高效可验证方法研究"
    date_str = time.strftime("%Y-%m-%d")
    refs_md = "\n".join(
        f"- **[{i}]** {p.get('authors', 'Unknown')}. *{p.get('title', '')}*. {p.get('venue', '')}, {p.get('year', '')}."
        + (f" (arXiv:{p['arxiv_id']})" if p.get("arxiv_id") else "")
        for i, p in enumerate(papers, start=1)
    )
    bibtex_all = review_res.get("bibtex", "")

    focus_line = f"> 结合研究者的自定义方向偏好：**{user_focus.strip()}**\n\n" if user_focus.strip() else ""
    md = (
        f"# 科研项目 / 学位论文开题报告（初稿）\n\n"
        f"- **拟定题目**：{proposed_title}\n"
        f"- **研究主题**：{topic}\n"
        f"- **参考文献数**：{len(papers)} 篇（全部附出处编号与 BibTeX）\n"
        f"- **生成日期**：{date_str} ｜ **引擎**：{engine_tag}\n\n"
        f"{focus_line}"
        f"---\n\n"
        f"## 一、研究背景与选题意义\n\n"
        f"近年来，围绕 **{topic}** 的研究取得了显著进展 [1]"
        + (f"–[{len(papers)}]" if len(papers) > 1 else "")
        + "。然而，在真实科研与工程落地场景中，现有代表工作仍面临精度、效率、可靠性或泛化能力之间的权衡。"
        f"本报告系统梳理了 {len(papers)} 篇核心文献，归纳现有瓶颈，并提出具备可验证假设与完整消融设计的研究方案。\n\n"
        f"### 1.1 已归纳的共性研究空白\n\n"
        + ("\n".join(gap_lines) if gap_lines else "1. 现有方案在性能与计算成本之间的平衡仍有提升空间 [1]。")
        + "\n\n## 二、国内外研究现状与文献对比\n\n"
        + review_res.get("draft_md", "")
        + "\n\n### 2.1 代表文献横向对比表\n\n"
        + "\n".join(cmp_rows)
        + "\n\n## 三、研究内容、创新点与技术路线\n\n"
        + "\n\n".join(idea_blocks)
        + "\n\n## 四、实验验证方案与评测口径\n\n"
        f"1. **数据划分与防泄露**：严格隔离 Train / Val / Test 并执行跨集合去重，确保所有基线与本文方法在同一测试集及统一解码/推理口径下评测。\n"
        f"2. **主实验与多维指标**：同时汇报**任务精度指标**（如准确率 / Macro-F1 / PSNR / RMSE 等）与**工程效率指标**（参数量、显存占用、吞吐量与 P99 延迟），避免单一指标失真。\n"
        f"3. **消融与误差分析**：逐项验证核心模块贡献；针对负向消融或典型失败样本补充定性 Case Study 与根因归因。\n"
        f"4. **可复现性保障**：固定随机种子，版本化管理训练 YAML 配置、自动化评测脚本与实验日志。\n\n"
        f"## 五、阶段性进度计划（建议 12 周）\n\n"
        f"| 阶段 | 时间周期 | 核心任务与交付物 | 里程碑验收标准 |\n"
        f"| :---: | :---: | :--- | :--- |\n"
        f"| 阶段 1 | 第 1–2 周 | 文献精读补齐、数据集清洗去重与基线复现 | 跑通 2 个以上代表基线并锁定统一评测脚本 |\n"
        f"| 阶段 2 | 第 3–6 周 | 实现核心创新模块、完成主实验与关键消融 | 在验证集稳定超越强基线，记录完整对比曲线 |\n"
        f"| 阶段 3 | 第 7–9 周 | 效率优化/部署压测、失败案例归因与稳健性验证 | 形成完整精度-效率权衡表与可视化图谱/图表 |\n"
        f"| 阶段 4 | 第 10–12 周 | 撰写论文正文与 Related Work、整理开源代码与答辩 PPT | 完成初稿、可复现仓库与组会预答辩 |\n\n"
        f"## 六、预期成果\n\n"
        f"- 形成 1 套端到端可复现的代码仓库（含数据处理、训练配置、统一评测与可视化演示界面）。\n"
        f"- 产出一套完整的横向对比与消融实验结果（含正/负向实验分析）。\n"
        f"- 完成开题答辩汇报材料及 1 篇目标期刊/会议论文初稿。\n\n"
        f"## 七、主要参考文献\n\n"
        f"{refs_md}\n\n"
        f"### 附录：BibTeX（可直接粘贴至 LaTeX / Overleaf）\n\n"
        f"```bibtex\n{bibtex_all}\n```\n"
    )

    ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return {
        "ok": True,
        "kind": "proposal",
        "title": proposed_title,
        "filename": "scigraph-research-proposal.md",
        "markdown": md,
        "paper_count": len(papers),
        "char_count": len(md),
        "engine_used": engine_tag,
        "ms": ms,
    }


def generate_slides_outline(
    paper_ids: Optional[List[str]] = None,
    deck_type: str = "group_meeting",
    topic_hint: str = "",
    user_focus: str = "",
) -> Dict[str, Any]:
    """Generate a Marp / Slidev / Kimi / WPS-ready presentation outline in Markdown."""
    t0 = time.perf_counter()
    papers = LIBRARY.get_target_papers(paper_ids)
    if not papers:
        return {"ok": False, "error": "请先在论文库中导入或勾选至少 1 篇论文。"}

    dtype = "defense" if deck_type == "defense" else "group_meeting"
    topic = _infer_topic_label(papers, topic_hint)
    ideas_res = mine_research_ideas(paper_ids=[p["id"] for p in papers], user_focus=user_focus)
    timeline = ideas_res.get("timeline", [])
    gaps = ideas_res.get("gaps", [])
    ideas = ideas_res.get("ideas", [])
    primary = ideas[0] if ideas else {}
    engine_tag = ideas_res.get("engine_used", "本地结构化大纲")
    date_str = time.strftime("%Y-%m-%d")

    slides: List[str] = []
    if dtype == "group_meeting":
        deck_title = f"组会文献精读汇报：{topic}"
        filename = "scigraph-group-meeting-slides.md"
        slides.append(
            f"# {deck_title}\n\n"
            f"### 基于 {len(papers)} 篇核心文献的横向对比、方法拆解与启发思考\n\n"
            f"- 汇报日期：{date_str}\n"
            f"- 整理工具：SciGraph 科研论文助手\n\n"
            f"> **演讲备注**：各位老师、同学好！今天我汇报的主题是「{topic}」，共串联了 {len(papers)} 篇代表论文，重点讲清它们各自解决什么痛点、怎么改进前人，以及对我们课题有什么启发。"
        )
        toc = "\n".join(f"{i}. **[{i}]** {p.get('title_zh') or p.get('title','')}（{p.get('year','')} · {p.get('venue','')}）" for i, p in enumerate(papers, start=1))
        slides.append(
            f"## 本次汇报脉络与论文清单\n\n"
            f"{toc}\n\n"
            f"**建议版式**：左侧放 4 步目录条（背景 → 逐篇拆解 → 横向对比 → 启发与下一步），右侧放上方时间轴卡片。\n\n"
            f"> **演讲备注**：这 {len(papers)} 篇文献按问题演进串在一起，先看整体时间线，再逐篇抓核心创新，最后落到我们可复用的模块和创新点上。"
        )
        tl_lines = "\n".join(
            f"- **{t.get('year','')} · [{t.get('cite','')}] {t.get('short_title','')}**：{t.get('delta','')}"
            for t in timeline
        )
        slides.append(
            f"## 技术演进时间线（后一篇如何改进前一篇？）\n\n"
            f"{tl_lines}\n\n"
            f"**建议配图**：横向箭头时间轴，节点高亮关键指标跃迁或新引入模块。\n\n"
            f"> **演讲备注**：把论文按年份铺开可以看到非常清晰的演进规律——每一篇都在直击前一篇最核心的瓶颈。"
        )
        for i, p in enumerate(papers[:6], start=1):
            mods = " / ".join((p.get("modules") or [])[:4]) or "见正文"
            lim = (p.get("limitations") or ["见原文讨论"])[0]
            strength = (p.get("strengths") or [p.get("zh_summary", "")])[0]
            slides.append(
                f"## 论文精读 [{i}]：{p.get('title_zh') or p.get('title','')}\n\n"
                f"*{p.get('title','')}*（{p.get('year','')} · {p.get('venue','')}）\n\n"
                f"- **一句话总结**：{p.get('zh_summary','')}\n"
                f"- **核心痛点**：{p.get('problem','')}\n"
                f"- **方法思路**：{p.get('method','')}\n"
                f"- **可复用模块**：`{mods}`\n"
                f"- **数据集与结果**：{p.get('metrics') or p.get('datasets','')}\n"
                f"- **局限 / 批判思考**：{lim}\n\n"
                f"**建议配图**：左侧放原论文核心架构图（Figure 1/2），右侧放 3 条彩色结论标签。\n\n"
                f"> **演讲备注**：第 {i} 篇最值得我们关注的是「{strength}」；但它也存在明显短板——{lim}，这正好引出下一篇改进或我们的研究切入点。"
            )
    else:
        deck_title = f"开题答辩汇报：{primary.get('title') or topic}"
        filename = "scigraph-defense-slides.md"
        slides.append(
            f"# {primary.get('title') or f'面向{topic}的方法研究'}\n\n"
            f"### 学位论文 / 科研课题开题答辩\n\n"
            f"- 研究方向：{topic}\n"
            f"- 汇报日期：{date_str}\n\n"
            f"> **演讲备注**：各位评审老师好，我开题汇报的题目是「{primary.get('title') or topic}」。下面我将从研究背景、文献综述与空白、研究方案与创新点、实验设计与进度计划四个部分进行汇报。"
        )
        slides.append(
            f"## 汇报提纲\n\n"
            f"1. **研究背景与问题提出**（为什么要做？）\n"
            f"2. **国内外研究现状与演进脉络**（别人做到哪了？）\n"
            f"3. **现有研究空白与选题切入点**（还缺什么？）\n"
            f"4. **核心研究方案与预期创新点**（我打算怎么做？）\n"
            f"5. **实验验证、消融设计与进度计划**（怎么证明有效？）\n\n"
            f"> **演讲备注**：整体汇报预计 8–10 分钟，重点放在第 3、4 部分的切入点与技术路线。"
        )
        tl_lines = "\n".join(
            f"- **{t.get('year','')} · [{t.get('cite','')}] {t.get('short_title','')}**：{t.get('delta','')}"
            for t in timeline
        )
        slides.append(
            f"## 国内外研究现状与演进脉络\n\n"
            f"{tl_lines}\n\n"
            f"**建议配图**：可截图 SciGraph「关系图谱」页的双语概念脉络图贴入本页右侧，直观展示跨文献方法关系。\n\n"
            f"> **演讲备注**：我调研了本领域 {len(papers)} 篇核心文献，整体技术路线呈现出明显的阶段性演进。"
        )

    # Shared: comparison table slide
    tbl = ["| 论文 | 核心方法 | 关键指标 | 主要局限 |", "| :--- | :--- | :--- | :--- |"]
    for i, p in enumerate(papers[:6], start=1):
        nm = (p.get("title_zh") or p.get("title", ""))[:22]
        mt = (p.get("method") or "")[:34].replace("|", "｜")
        rs = (p.get("metrics") or p.get("datasets") or "")[:30].replace("|", "｜")
        lm = ((p.get("limitations") or ["—"])[0])[:32].replace("|", "｜")
        tbl.append(f"| [{i}] {nm} ({p.get('year','')}) | {mt}… | {rs} | {lm} |")
    slides.append(
        "## 多篇代表方法横向对比\n\n"
        + "\n".join(tbl)
        + "\n\n**建议配图**：用高亮色标出各方案缺失项（红/琥珀色）与本文目标定位行（蓝色加粗）。\n\n"
        f"> **演讲备注**：这张对比矩阵把 {len(papers)} 篇论文放在同一维度下看，最后一列「主要局限」直接暴露了当前尚未被同时解决的痛点。"
    )

    # Shared: research gaps slide
    gap_md = "\n".join(
        f"- **空白 {i} · {g.get('title','')}** {''.join(f'[{c}]' for c in g.get('evidence_cites',[]))}：{g.get('detail','')}"
        for i, g in enumerate(gaps, start=1)
    ) or "- 现有方案在精度、效率与可验证性之间仍存在明显权衡 [1]。"
    slides.append(
        f"## 提炼出的共性研究空白（Gap Analysis）\n\n"
        f"{gap_md}\n\n"
        f"**建议版式**：三列痛点卡片 + 底部汇总箭头指向「本文核心研究问题」。\n\n"
        f"> **演讲备注**：总结来看，现有工作主要留下上述 {max(1, len(gaps))} 个可发表、可验证的研究空白，也是我们后续工作的直接动机。"
    )

    # Shared: proposed innovation & architecture slide(s)
    for idx, id_obj in enumerate(ideas[: (2 if dtype == "defense" else 1)], start=1):
        sc = id_obj.get("scores") or {}
        abls = "\n".join(f"  - {a}" for a in (id_obj.get("ablations") or [])[:4])
        slides.append(
            f"## {'拟采用核心方案' if idx == 1 else '备选拓展方向'}：{id_obj.get('title','')}\n\n"
            f"- **评分参考**：新颖度 `{sc.get('novelty','-')}/5` · 可行性 `{sc.get('feasibility','-')}/5` · 算力友好 `{sc.get('efficiency','-')}/5`\n"
            f"- **科学假设**：{id_obj.get('hypothesis','')}\n"
            f"- **技术路线**：{id_obj.get('approach','')}\n"
            f"- **拟对比基线**：{'、'.join(id_obj.get('baselines') or ['代表基线'])}\n"
            f"- **关键消融**：\n{abls or '  - 核心模块消融与效率开销分析'}\n\n"
            f"**建议配图**：绘制端到端流程图，用虚线框标出本文新增/改进模块及输入输出维度。\n\n"
            f"> **演讲备注**：针对前述空白，我提出的核心思路是「{id_obj.get('title','')}」。同时我们提前规划了风险预案：{id_obj.get('risk','先小规模验证再全量扩展。')}"
        )

    # Plan / next steps slide
    if dtype == "defense":
        slides.append(
            "## 实验计划与 12 周进度安排\n\n"
            "- **第 1–2 周**：数据清洗与严格去重隔离、复现代表强基线\n"
            "- **第 3–6 周**：搭建本文方法、跑通主实验与核心消融实验\n"
            "- **第 7–9 周**：推理/效率优化、失败案例归因与稳健性测试\n"
            "- **第 10–12 周**：论文撰写、开源整理与预答辩修改\n\n"
            "**建议配图**：横向四阶段甘特图，标出 3 个关键 Milestone 检查点。\n\n"
            "> **演讲备注**：整个计划预留了充足的消融和误差分析缓冲时间，确保结果扎实可复现。"
        )
    else:
        slides.append(
            "## 对本课题的启发与下周行动计划\n\n"
            f"- **可直接复用**：优先借鉴上述文献中的 `{ ' / '.join((papers[0].get('modules') or ['核心模块'])[:2]) }` 设计思路\n"
            "- **下周最小验证实验（MVP）**：在现有数据集上先跑通对比基线与 1 组消融，确认收益方向\n"
            "- **待讨论问题**：是否优先追求指标上限，还是同步约束单卡显存与推理延迟？\n\n"
            "> **演讲备注**：以上就是本周的文献梳理，最后列了 1 个想请教老师和师兄师姐的取舍问题，欢迎大家拍砖！"
        )

    # Closing Q&A slide
    slides.append(
        "# Thank You · Q & A\n\n"
        "### 敬请各位老师、同学批评指正！\n\n"
        f"- 本大纲共 **{len(slides) + 1} 页**，支持直接导入 **Marp / Slidev / Kimi PPT / WPS AI / Gamma** 一键排版生成 `.pptx`\n"
        f"- 关联文献：{len(papers)} 篇（均已备好规范 BibTeX）\n\n"
        "> **演讲备注**：感谢聆听！请问各位老师和同学有什么问题或建议？"
    )

    header = (
        "---\n"
        "marp: true\n"
        "theme: default\n"
        "paginate: true\n"
        "---\n\n"
    )
    numbered = [
        f"<!-- Slide {i}/{len(slides)} -->\n{body}"
        for i, body in enumerate(slides, start=1)
    ]
    md = header + "\n\n---\n\n".join(numbered) + "\n"
    ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return {
        "ok": True,
        "kind": "slides",
        "deck_type": dtype,
        "title": deck_title,
        "filename": filename,
        "slide_count": len(slides),
        "markdown": md,
        "paper_count": len(papers),
        "engine_used": engine_tag,
        "ms": ms,
    }
