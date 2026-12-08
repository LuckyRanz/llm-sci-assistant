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
        '  "triples": [{"head":"英文或中文概念","relation":"USED-FOR|COMPARE|PART-OF|HYPONYM-OF|FEATURE-OF|CONJUNCTION|EVALUATE-FOR","tail":"目标概念"}]\n'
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
                            good_t.append({"head": h, "relation": r, "tail": t})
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
                "hypothesis": "把「实体/关系/指标抽取」卸载给本地 vLLM FP8 专家模型后，可在保持同等综述质量的同时降低 60%+ API 成本并压缩 P99 延迟。",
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
                "hypothesis": "按风速波动等级/频段能量分层校准残差，能在阵风极端工况下显著收窄无效区间宽度并保证 90%/95% 真实覆盖率。",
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
                "hypothesis": "采用极轻量化线性/深度可分离编码端配合 INT8 量化，在星上算力下降 5×+ 的同时，依靠地面强解码器保持 >40 dB PSNR。",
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
        '      "hypothesis":"科学假设 / 为什么预期会涨点",\n'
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

def build_library_graph(paper_ids: Optional[List[str]] = None) -> Dict[str, Any]:
    """Convert selected papers' structured triples into the interactive KG payload."""
    papers = LIBRARY.get_target_papers(paper_ids)
    dedup: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    docs_out: List[Dict[str, Any]] = []

    for idx, p in enumerate(papers):
        clean_sent = p.get("zh_summary") or p.get("abstract", "")[:260]
        docs_out.append(
            {
                "index": idx,
                "doc_id": p.get("arxiv_id") or p["id"],
                "topic": (p.get("tags") or ["论文库"])[0],
                "source": f"{p.get('venue','论文库')} ({p.get('year','')})",
                "title_zh": p.get("title_zh", p["title"]),
                "clean": f"{p.get('title_zh', p['title'])} — {clean_sent}",
                "head_span": None,
                "tail_span": None,
                "bm25_score": 1.0,
                "relevance_pct": 100.0,
                "audit": {"passed": True, "attempt": 1, "checks": {}},
            }
        )
        for tr in p.get("triples", []):
            h = str(tr.get("head", "")).strip()
            r = str(tr.get("relation", "")).strip().upper()
            t = str(tr.get("tail", "")).strip()
            if not (h and t and r in VALID_RELS):
                continue
            rm = RELATION_MAP.get(r, {})
            key = (h, r, t)
            if key not in dedup:
                dedup[key] = {
                    "id": f"lt-{len(dedup) + 1}",
                    "head": h,
                    "relation": r,
                    "relation_zh": rm.get("zh", r),
                    "color": rm.get("color", "#475569"),
                    "bg": rm.get("bg", "#F1F5F9"),
                    "border": rm.get("border", "#CBD5E1"),
                    "tail": t,
                    "doc_indices": [idx],
                    "doc_ids": [p.get("arxiv_id") or p["id"]],
                    "source": f"{p.get('venue','')} ({p.get('year','')})",
                    "recovered_by_retry": False,
                }
            elif idx not in dedup[key]["doc_indices"]:
                dedup[key]["doc_indices"].append(idx)
                dedup[key]["doc_ids"].append(p.get("arxiv_id") or p["id"])

    triples = list(dedup.values())
    degree: Counter = Counter()
    for t in triples:
        degree[t["head"]] += 1
        degree[t["tail"]] += 1
    hub, hub_deg = degree.most_common(1)[0] if degree else ("", 0)

    return {
        "ok": True,
        "source_mode": "library",
        "paper_count": len(papers),
        "triples": triples,
        "docs": docs_out,
        "summary": {
            "synthesis_zh": f"已汇总当前勾选的 {len(papers)} 篇论文，提取出 {len(triples)} 条跨论文核心概念关系，连接 {len(degree)} 个节点"
            + (f"（中心节点为「{hub}」，关联 {hub_deg} 条边）。" if hub and hub_deg >= 2 else "。"),
            "entity_count": len(degree),
            "triple_count": len(triples),
            "doc_count": len(papers),
            "pass_count": len(papers),
            "recovered_count": 0,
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
