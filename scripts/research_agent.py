"""SciGraph v3.5 Tool-Calling Research Agent (inspired by ModelScope-Agent).

Design highlights:
1. Declarative Tool Registry (`BaseTool` + `@register_tool` + `TOOL_REGISTRY`),
   mirroring ModelScope-Agent's extensible plugin tool contract with JSON Schema
   parameter specs and plain-Chinese descriptions for non-AI readers.
2. Seven genuinely callable research tools spanning the full paper workflow:
   - `list_library_papers`     : Inspect selected papers & indexing status
   - `search_paper_sections`   : Bilingual Okapi BM25 passage & section locator
   - `compare_selected_papers` : Side-by-side comparison matrix for chosen papers
   - `search_arxiv_papers`     : Live free arXiv Atom API search (with one-click import payload)
   - `extract_sci_relation`    : SciERC 7-relation expert extractor + 3-gate verifier
   - `mine_research_gaps`      : Evolution timeline, research gaps & scored proposals
   - `generate_writing_asset`  : Related Work draft, full Proposal (.md), or PPT slides (.md)
3. Dual-engine ReAct execution loop (Thought -> Action -> Observation -> Final Answer):
   - Live LLM mode (DashScope Qwen / ModelScope API-Inference / DeepSeek / local vLLM):
     passes enabled tool JSON schemas and multi-turn memory for genuine agentic tool choice.
   - Offline deterministic mode (zero GPU, zero API key): parses bilingual intent,
     chaining (up to 3 real tool steps), and coreference ("第2篇", "刚才那两篇", "这篇")
     while calling the exact same registered Python tools and timing every step.
4. Thread-safe multi-turn `SessionStore` + automatic `[1]..[N]` citation verification.
"""

from __future__ import annotations

import json
import re
import threading
import time
import uuid
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple, Type

import requests

try:
    from .benchmarks import RELATION_MAP
    from .paper_engine import (
        LIBRARY,
        _expand_query_terms,
        _parse_json_loose,
        _tokenize_bilingual,
        generate_proposal_markdown,
        generate_related_work,
        generate_slides_outline,
        mine_research_ideas,
        parse_paper_sections,
        search_arxiv,
    )
    from .sci_agent import ENGINE_CONFIG, SimpleBM25, extract_single_sentence
except ImportError:  # pragma: no cover
    from benchmarks import RELATION_MAP
    from paper_engine import (
        LIBRARY,
        _expand_query_terms,
        _parse_json_loose,
        _tokenize_bilingual,
        generate_proposal_markdown,
        generate_related_work,
        generate_slides_outline,
        mine_research_ideas,
        parse_paper_sections,
        search_arxiv,
    )
    from sci_agent import ENGINE_CONFIG, SimpleBM25, extract_single_sentence


# ==================== ModelScope-Agent Style Tool Registry ====================

class BaseTool(ABC):
    """Unified tool interface registered in `TOOL_REGISTRY`."""

    name: str = ""
    name_zh: str = ""
    category: str = "library"
    description: str = ""
    plain_desc: str = ""
    requires_network: bool = False
    default_enabled: bool = True
    parameters: Dict[str, Any] = {"type": "object", "properties": {}, "required": []}

    def schema_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "name_zh": self.name_zh,
            "category": self.category,
            "description": self.description,
            "plain_desc": self.plain_desc,
            "requires_network": self.requires_network,
            "default_enabled": self.default_enabled,
            "parameters": self.parameters,
        }

    @abstractmethod
    def call(self, params: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
        """Execute tool and return `summary`, `observation`, plus optional structured artifacts."""


TOOL_REGISTRY: Dict[str, BaseTool] = {}


def register_tool(name: str) -> Callable[[Type[BaseTool]], Type[BaseTool]]:
    """Class decorator registering a `BaseTool` implementation by unique name."""

    def _decorator(cls: Type[BaseTool]) -> Type[BaseTool]:
        inst = cls()
        inst.name = name
        TOOL_REGISTRY[name] = inst
        return cls

    return _decorator


def list_registered_tools() -> List[Dict[str, Any]]:
    return [tool.schema_dict() for tool in TOOL_REGISTRY.values()]


def _subset_papers(papers: List[Dict[str, Any]], indices: Optional[List[int]]) -> List[Tuple[int, Dict[str, Any]]]:
    indexed = list(enumerate(papers, start=1))
    if not indices:
        return indexed
    chosen = [(i, p) for i, p in indexed if i in set(indices)]
    return chosen or indexed


@register_tool("list_library_papers")
class ListLibraryPapersTool(BaseTool):
    name_zh = "论文库总览"
    category = "library"
    description = "List all currently selected papers with [1..N] citation numbers, year, venue, tags, and whether full text is indexed."
    plain_desc = "查看当前已勾选了哪些论文、年份和编号"
    parameters = {"type": "object", "properties": {}, "required": []}

    def call(self, params: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
        papers = ctx["papers"]
        lines = []
        for i, p in enumerate(papers, start=1):
            ft_flag = f"全文 {len(p.get('full_text') or '')} 字" if p.get("full_text") else "结构化摘要"
            lines.append(
                f"[{i}] {p.get('title_zh') or p.get('title')} ({p.get('year','')}, {p.get('venue','')}, {ft_flag}) — {p.get('zh_summary','')[:90]}"
            )
        return {
            "ok": True,
            "summary": f"读取到当前 {len(papers)} 篇已选论文的清单与索引状态",
            "observation": "\n".join(lines) if lines else "当前论文库为空。",
            "paper_indices": list(range(1, len(papers) + 1)),
        }


@register_tool("search_paper_sections")
class SearchPaperSectionsTool(BaseTool):
    name_zh = "章节原文检索"
    category = "retrieval"
    description = "Search exact sections and passages across selected papers (or specific 1-based paper_indices) using bilingual BM25."
    plain_desc = "在论文各章节或 PDF 正文中精确定位原话证据"
    parameters = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Search keywords or question in Chinese or English."},
            "paper_indices": {
                "type": "array",
                "items": {"type": "integer"},
                "description": "Optional 1-based paper numbers to restrict search, e.g. [1, 2].",
            },
            "section_category": {
                "type": "string",
                "enum": ["all", "abstract", "intro", "related", "method", "experiments", "limitations", "conclusion"],
                "description": "Optional academic section filter.",
            },
            "top_k": {"type": "integer", "description": "Number of top snippets to return (default 5)."},
        },
        "required": ["query"],
    }

    def call(self, params: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
        papers = ctx["papers"]
        query = str(params.get("query") or ctx.get("user_message") or "").strip()
        raw_idx = params.get("paper_indices") or []
        indices = [int(x) for x in raw_idx if str(x).isdigit()]
        sec_cat = str(params.get("section_category") or "all").strip().lower()
        top_k = max(1, min(int(params.get("top_k") or 5), 8))

        target = _subset_papers(papers, indices)
        chunks: List[Dict[str, Any]] = []
        for cite, p in target:
            secs, _ = parse_paper_sections(p)
            for s in secs:
                if sec_cat != "all" and s["category"] != sec_cat:
                    continue
                for para in s["paragraphs"][:4]:
                    if len(para.strip()) >= 15:
                        chunks.append(
                            {
                                "cite": cite,
                                "paper_id": p["id"],
                                "title": p.get("title_zh") or p.get("title", ""),
                                "title_en": p.get("title", ""),
                                "year": p.get("year", ""),
                                "section": s["title"],
                                "category": s["category"],
                                "text": para.strip()[:520],
                            }
                        )
        # Fallback to all categories if strict filter matched nothing
        if not chunks and sec_cat != "all":
            for cite, p in target:
                secs, _ = parse_paper_sections(p)
                for s in secs[:3]:
                    chunks.append(
                        {
                            "cite": cite,
                            "paper_id": p["id"],
                            "title": p.get("title_zh") or p.get("title", ""),
                            "title_en": p.get("title", ""),
                            "year": p.get("year", ""),
                            "section": s["title"],
                            "category": s["category"],
                            "text": s["text"][:520],
                        }
                    )

        if not chunks:
            return {"ok": True, "summary": "未检索到可匹配的论文章节", "observation": "暂无论文片段。", "evidences": []}

        expanded_q, zh_hits = _expand_query_terms(query)
        tokenized_docs = [_tokenize_bilingual(f"{c['title']} {c['title_en']} {c['section']} {c['text']}") for c in chunks]
        q_toks = _tokenize_bilingual(expanded_q)
        bm25 = SimpleBM25(tokenized_docs)
        scores = bm25.get_scores(q_toks) if q_toks else [1.0] * len(chunks)
        ranked = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)

        chosen: List[Dict[str, Any]] = []
        seen_cites = set()
        # Pass 1: diversify across referenced papers
        for i in ranked:
            c = chunks[i]
            if c["cite"] not in seen_cites:
                chosen.append({**c, "score": round(float(scores[i]), 2)})
                seen_cites.add(c["cite"])
            if len(chosen) >= min(top_k, len(target)):
                break
        # Pass 2: fill remaining slots by pure relevance
        chosen_keys = {(c["cite"], c["section"], c["text"][:40]) for c in chosen}
        for i in ranked:
            if len(chosen) >= top_k:
                break
            c = chunks[i]
            k = (c["cite"], c["section"], c["text"][:40])
            if k not in chosen_keys:
                chosen.append({**c, "score": round(float(scores[i]), 2)})
                chosen_keys.add(k)

        obs_lines = [f"[{c['cite']}]《{c['title']}》· {c['section']}：{c['text']}" for c in chosen]
        extra = f"（扩展检索词 {', '.join(zh_hits[:2])}）" if zh_hits else ""
        return {
            "ok": True,
            "summary": f"定位到 {len(chosen)} 条最相关章节证据，覆盖 {sorted(seen_cites)} 号论文{extra}",
            "observation": "\n".join(obs_lines),
            "evidences": chosen,
            "paper_indices": sorted(seen_cites),
        }


@register_tool("compare_selected_papers")
class CompareSelectedPapersTool(BaseTool):
    name_zh = "多篇横向对比"
    category = "analysis"
    description = "Compare two or more papers side by side across problem, core method/modules, metrics, and limitations."
    plain_desc = "把指定几篇论文的痛点、方法、指标与缺点做成对比表"
    parameters = {
        "type": "object",
        "properties": {
            "paper_indices": {
                "type": "array",
                "items": {"type": "integer"},
                "description": "Optional 1-based paper numbers to compare (defaults to all selected papers).",
            },
            "aspect": {
                "type": "string",
                "enum": ["all", "method", "metrics", "limitations"],
                "description": "Comparison focus.",
            },
        },
        "required": [],
    }

    def call(self, params: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
        papers = ctx["papers"]
        raw_idx = params.get("paper_indices") or []
        indices = [int(x) for x in raw_idx if str(x).isdigit()]
        target = _subset_papers(papers, indices)
        if not target:
            return {"ok": False, "summary": "没有可供对比的论文", "observation": "请先勾选至少 1 篇论文。"}

        def _c(txt: str, lim: int = 84) -> str:
            s = re.sub(r"\s+", " ", (txt or "—").replace("|", "｜")).strip()
            return s[:lim] + ("…" if len(s) > lim else "")

        rows = [
            "| 编号 | 论文 (年份) | 要解决的痛点 | 核心方法 / 模块 | 关键指标 | 主要局限 |",
            "| :---: | :--- | :--- | :--- | :--- | :--- |",
        ]
        evidences = []
        for cite, p in target:
            mods = "、".join((p.get("modules") or [])[:3])
            meth = f"{p.get('method','')}" + (f"（模块：{mods}）" if mods else "")
            lim = (p.get("limitations") or ["见原文"])[0]
            rows.append(
                f"| [{cite}] | {_c(p.get('title_zh') or p.get('title',''), 36)} ({p.get('year','')}) | "
                f"{_c(p.get('problem',''))} | {_c(meth, 96)} | {_c(p.get('metrics') or p.get('datasets',''))} | {_c(lim)} |"
            )
            evidences.append(
                {
                    "cite": cite,
                    "paper_id": p["id"],
                    "title": p.get("title_zh") or p.get("title", ""),
                    "section": "横向对比摘要",
                    "text": f"方法：{p.get('method','')}；结果：{p.get('metrics','')}；局限：{lim}",
                }
            )
        md_table = "\n".join(rows)
        cites = [c for c, _ in target]
        return {
            "ok": True,
            "summary": f"已对齐对比 {cites} 号共 {len(target)} 篇论文",
            "observation": md_table,
            "markdown_table": md_table,
            "evidences": evidences,
            "paper_indices": cites,
        }


@register_tool("search_arxiv_papers")
class SearchArxivPapersTool(BaseTool):
    name_zh = "联网搜 arXiv"
    category = "web"
    description = "Search live recent papers on arXiv (free Atom API, auto-expands Chinese research terms) so users can inspect or one-click import them."
    plain_desc = "免费联网检索 arXiv 最新真论文，结果可直接一键入库"
    requires_network = True
    parameters = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Keywords in Chinese or English."},
            "max_results": {"type": "integer", "description": "Number of papers to fetch (1-6, default 3)."},
        },
        "required": ["query"],
    }

    def call(self, params: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
        q = str(params.get("query") or "").strip()
        if not q:
            return {"ok": False, "summary": "缺少 arXiv 搜索关键词", "observation": "请提供搜索关键词。"}
        max_r = max(1, min(int(params.get("max_results") or 3), 6))
        res = search_arxiv(q, max_results=max_r)
        if not res.get("ok"):
            return {
                "ok": False,
                "summary": "arXiv 暂不可达（已降级提示）",
                "observation": res.get("error", "arXiv 网络请求失败"),
                "arxiv_candidates": [],
            }
        items = res.get("results") or []
        lines = [
            f"- **{it['title']}** ({it['published']}, arXiv:{it['arxiv_id']}) — {it['abstract'][:150]}…"
            for it in items
        ]
        return {
            "ok": True,
            "summary": f"检索到 {len(items)} 篇 arXiv 真实论文（查询词：{res.get('query_used', q)}）",
            "observation": "\n".join(lines) if lines else "未搜到相关 arXiv 论文，建议换用更具体的英文术语。",
            "arxiv_candidates": items,
            "query_used": res.get("query_used", q),
        }


@register_tool("extract_sci_relation")
class ExtractSciRelationTool(BaseTool):
    name_zh = "专家关系抽取"
    category = "expert_model"
    description = "Call the domain-specialized SciERC 7-relation extractor (Qwen2.5-7B LoRA + vLLM FP8 when connected) with 3-gate hallucination verification on a marked sentence using [[head]] and <<tail>>."
    plain_desc = "调用微调专家模型判断英文科研句中两个概念的 7 类关系并过 3 道防编造检查"
    parameters = {
        "type": "object",
        "properties": {
            "sentence": {"type": "string", "description": "Scientific sentence containing [[head]] and <<tail>> or plain text."},
            "head": {"type": "string", "description": "Optional verbatim head entity span."},
            "tail": {"type": "string", "description": "Optional verbatim tail entity span."},
        },
        "required": ["sentence"],
    }

    def call(self, params: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
        sent = str(params.get("sentence") or "").strip()
        head = params.get("head") or None
        tail = params.get("tail") or None
        res = extract_single_sentence(sent, head=head, tail=tail, simulate_hallucination=False)
        if not res.get("ok"):
            return {"ok": False, "summary": "未能识别标注实体", "observation": res.get("error", "请用 [[词A]] 和 <<词B>> 标出概念。")}
        triple = res.get("result") or {}
        rel = triple.get("relation", "")
        rel_zh = RELATION_MAP.get(rel, {}).get("zh", rel)
        passed = bool((res.get("audit") or {}).get("passed"))
        verdict = "3 道防编造校验全部通过" if passed else "未通过防编造校验（已拦截）"
        return {
            "ok": True,
            "summary": f"抽取结果：{triple.get('head','')} —[{rel_zh} / {rel}]→ {triple.get('tail','')}（{verdict}）",
            "observation": json.dumps({"triple": triple, "relation_zh": rel_zh, "verified": passed, "engine": res.get("engine_used")}, ensure_ascii=False),
            "extracted_triple": {**triple, "relation_zh": rel_zh, "verified": passed, "engine_used": res.get("engine_used", "")},
        }


@register_tool("mine_research_gaps")
class MineResearchGapsTool(BaseTool):
    name_zh = "创新点与空白挖掘"
    category = "analysis"
    description = "Analyze cross-paper evolution timeline, recurring research limitations/gaps, and generate scored innovation proposals with ablations."
    plain_desc = "提炼共性研究空白并给出带评分和消融清单的开题创新点"
    parameters = {
        "type": "object",
        "properties": {
            "user_focus": {"type": "string", "description": "Optional researcher focus or specialty to tailor ideas."},
            "paper_indices": {
                "type": "array",
                "items": {"type": "integer"},
                "description": "Optional 1-based paper numbers.",
            },
        },
        "required": [],
    }

    def call(self, params: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
        papers = ctx["papers"]
        raw_idx = params.get("paper_indices") or []
        indices = [int(x) for x in raw_idx if str(x).isdigit()]
        target = _subset_papers(papers, indices)
        pids = [p["id"] for _, p in target]
        focus = str(params.get("user_focus") or "").strip()
        res = mine_research_ideas(paper_ids=pids, user_focus=focus)
        if not res.get("ok"):
            return {"ok": False, "summary": "创新点分析失败", "observation": res.get("error", "")}
        gaps = res.get("gaps") or []
        ideas = res.get("ideas") or []
        lines = ["【共性研究空白】"]
        for i, g in enumerate(gaps, start=1):
            cites = "".join(f"[{c}]" for c in g.get("evidence_cites", []))
            lines.append(f"{i}. {g.get('title')} {cites}：{g.get('detail')}")
        lines.append("\n【备选创新点提案】")
        for i, id_obj in enumerate(ideas, start=1):
            sc = id_obj.get("scores") or {}
            lines.append(
                f"{i}. **{id_obj.get('title')}**（新颖 {sc.get('novelty','-')}/5 · 可行 {sc.get('feasibility','-')}/5 · 算力 {sc.get('efficiency','-')}/5）\n"
                f"   - 假设：{id_obj.get('hypothesis')}\n"
                f"   - 路线：{id_obj.get('approach')}"
            )
        return {
            "ok": True,
            "summary": f"提炼出 {len(gaps)} 个研究空白与 {len(ideas)} 个可执行创新点",
            "observation": "\n".join(lines),
            "paper_indices": [c for c, _ in target],
        }


@register_tool("generate_writing_asset")
class GenerateWritingAssetTool(BaseTool):
    name_zh = "生成综述/开题/PPT大纲"
    category = "writing"
    description = "Generate a downloadable Markdown asset: Related Work draft (zh/en), full thesis proposal outline, or presentation slides outline (group_meeting / defense)."
    plain_desc = "一键产出 Related Work 综述、开题报告或组会/答辩 PPT 大纲（支持直接下载）"
    parameters = {
        "type": "object",
        "properties": {
            "asset_type": {
                "type": "string",
                "enum": ["related_work_zh", "related_work_en", "proposal", "slides_meeting", "slides_defense"],
                "description": "Type of deliverable to draft.",
            },
            "topic_hint": {"type": "string", "description": "Optional topic title."},
        },
        "required": ["asset_type"],
    }

    def call(self, params: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
        papers = ctx["papers"]
        pids = [p["id"] for p in papers]
        atype = str(params.get("asset_type") or "related_work_zh").strip()
        topic = str(params.get("topic_hint") or "").strip()

        if atype == "proposal":
            res = generate_proposal_markdown(paper_ids=pids, topic_hint=topic)
            label = "开题报告初稿 (.md)"
        elif atype == "slides_defense":
            res = generate_slides_outline(paper_ids=pids, deck_type="defense", topic_hint=topic)
            label = f"开题答辩 PPT 大纲（{res.get('slide_count', 0)} 页）"
        elif atype == "slides_meeting":
            res = generate_slides_outline(paper_ids=pids, deck_type="group_meeting", topic_hint=topic)
            label = f"组会精读 PPT 大纲（{res.get('slide_count', 0)} 页）"
        elif atype == "related_work_en":
            res = generate_related_work(paper_ids=pids, language="en", style="thematic", topic_hint=topic)
            res["markdown"] = res.get("draft_md", "")
            res["filename"] = "related-work-en.md"
            label = "英文 Related Work 草稿 (.md)"
        else:
            res = generate_related_work(paper_ids=pids, language="zh", style="thematic", topic_hint=topic)
            res["markdown"] = res.get("draft_md", "")
            res["filename"] = "related-work-zh.md"
            label = "中文 Related Work 草稿 (.md)"

        if not res.get("ok"):
            return {"ok": False, "summary": "生成文稿失败", "observation": res.get("error", "")}
        md = res.get("markdown", "")
        preview = md[:900] + ("\n\n…（完整内容请点击下方「预览 / 下载 .md」按钮查看）" if len(md) > 900 else "")
        return {
            "ok": True,
            "summary": f"已生成 {label}（共 {len(md)} 字符）",
            "observation": preview,
            "artifact": {
                "label": label,
                "filename": res.get("filename", "scigraph-export.md"),
                "markdown": md,
                "bibtex": res.get("bibtex", ""),
            },
            "paper_indices": list(range(1, len(papers) + 1)),
        }


# ==================== Multi-Turn Session Memory ====================

class SessionStore:
    """Bounded thread-safe in-memory conversation history store."""

    MAX_SESSIONS = 64
    MAX_MESSAGES = 16

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sessions: Dict[str, Dict[str, Any]] = {}

    def get_or_create(self, session_id: Optional[str]) -> Tuple[str, Dict[str, Any]]:
        sid = (session_id or "").strip()[:64] or f"sess-{uuid.uuid4().hex[:10]}"
        with self._lock:
            if sid not in self._sessions:
                if len(self._sessions) >= self.MAX_SESSIONS:
                    oldest = min(self._sessions.items(), key=lambda kv: kv[1]["updated_at"])[0]
                    self._sessions.pop(oldest, None)
                self._sessions[sid] = {
                    "messages": [],
                    "last_paper_indices": [],
                    "updated_at": time.time(),
                }
            sess = self._sessions[sid]
            sess["updated_at"] = time.time()
            return sid, {
                "messages": list(sess["messages"]),
                "last_paper_indices": list(sess["last_paper_indices"]),
            }

    def append_turn(self, sid: str, user_msg: str, assistant_msg: str, paper_indices: List[int]) -> int:
        with self._lock:
            sess = self._sessions.setdefault(
                sid, {"messages": [], "last_paper_indices": [], "updated_at": time.time()}
            )
            sess["messages"].append({"role": "user", "content": user_msg})
            sess["messages"].append({"role": "assistant", "content": assistant_msg[:2200]})
            if len(sess["messages"]) > self.MAX_MESSAGES:
                sess["messages"] = sess["messages"][-self.MAX_MESSAGES :]
            if paper_indices:
                sess["last_paper_indices"] = paper_indices[:8]
            sess["updated_at"] = time.time()
            return len(sess["messages"]) // 2

    def reset(self, sid: str) -> None:
        with self._lock:
            self._sessions.pop((sid or "").strip(), None)


SESSION_STORE = SessionStore()


# ==================== Coreference & Offline ReAct Planner ====================

_CN_DIGIT = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}


def _extract_referenced_indices(message: str, papers: List[Dict[str, Any]], prev_indices: List[int]) -> Tuple[List[int], bool]:
    """Resolve explicit ('第2篇', '[1][3]', title substring) and implicit ('这篇', '刚才那两篇') references."""
    n = len(papers)
    found: List[int] = []
    for m in re.finditer(r"第\s*([1-9]\d?|[一二三四五六七八九十])\s*篇", message):
        tok = m.group(1)
        val = int(tok) if tok.isdigit() else _CN_DIGIT.get(tok, 0)
        if 1 <= val <= n and val not in found:
            found.append(val)
    for m in re.finditer(r"\[([1-9]\d?)\]", message):
        val = int(m.group(1))
        if 1 <= val <= n and val not in found:
            found.append(val)
    low = message.lower()
    for i, p in enumerate(papers, start=1):
        # Match distinctive English prefix / acronym or short Chinese title
        for cand in [p.get("title", "").split(":")[0].strip(), (p.get("title_zh") or "").split("：")[0].strip()]:
            if len(cand) >= 4 and cand.lower() in low and i not in found:
                found.append(i)
        if p.get("arxiv_id") and p["arxiv_id"] in message and i not in found:
            found.append(i)
    if found:
        return found, False

    if prev_indices and any(k in message for k in ("刚才", "上面", "这两篇", "那两篇", "这几篇", "这篇", "那篇", "它的", "它们", "继续", "展开", "进一步")):
        valid_prev = [i for i in prev_indices if 1 <= i <= n]
        if valid_prev:
            return valid_prev, True
    return [], False


def _detect_section_filter(msg: str) -> str:
    low = msg.lower()
    if any(k in low for k in ("局限", "缺点", "不足", "缺陷", "短板", "limitation", "weakness", "drawback")):
        return "limitations"
    if any(k in low for k in ("实验", "指标", "数据集", "吞吐", "显存", "延迟", "精度", "结果", "experiment", "metric", "dataset", "benchmark")):
        return "experiments"
    if any(k in low for k in ("方法", "原理", "架构", "模块", "怎么做", "如何实现", "method", "architecture", "algorithm", "framework")):
        return "method"
    if any(k in low for k in ("痛点", "背景", "动机", "解决什么", "problem", "motivation", "background")):
        return "intro"
    if any(k in low for k in ("摘要", "总结", "一句话", "abstract", "tldr", "summary")):
        return "abstract"
    return "all"


def _extract_arxiv_query(msg: str, papers: List[Dict[str, Any]]) -> str:
    cleaned = re.sub(
        r"(帮我|请|再去|去|联网|在线|从|在|用)?\s*arxiv\s*(上|里|中)?\s*(补搜|搜索|搜一下|搜|查一下|查找|找)?\s*(\d+\s*篇)?(最新|相关|类似|前沿)?(的)?(真)?(论文|文献)?",
        " ",
        msg,
        flags=re.I,
    )
    cleaned = re.sub(r"[，。！？、,.!?:：；;“”\"']+", " ", cleaned).strip()
    if len(cleaned) >= 2:
        return cleaned[:100]
    tags = []
    for p in papers[:3]:
        for t in (p.get("tags") or [])[:2]:
            if t not in tags:
                tags.append(t)
    return " ".join(tags[:2]) or (papers[0].get("title", "")[:60] if papers else "LLM scientific agent")


def _plan_offline_steps(
    message: str,
    papers: List[Dict[str, Any]],
    prev_indices: List[int],
    enabled: set[str],
) -> List[Tuple[str, str, Dict[str, Any]]]:
    """Build a transparent 1-to-3 step ReAct execution plan matching user intent."""
    low = message.lower()
    ref_indices, used_coref = _extract_referenced_indices(message, papers, prev_indices)
    coref_note = f"（承接上轮记忆，指代 {ref_indices} 号论文）" if used_coref else (f"（锁定 {ref_indices} 号论文）" if ref_indices else "")
    plan: List[Tuple[str, str, Dict[str, Any]]] = []

    # 1. Explicit relation extraction request
    if ("[[" in message and "<<" in message) or any(k in low for k in ("抽关系", "抽取关系", "概念关系", "关系抽取", "判断关系", "relation extract")):
        if "extract_sci_relation" in enabled:
            sent = message
            m_colon = re.search(r"[:：]\s*(.+)$", message, flags=re.S)
            if m_colon and len(m_colon.group(1).strip()) >= 12:
                sent = m_colon.group(1).strip()
            if "[[" not in sent and papers:
                # Offer extraction on the focused paper's first triple if user didn't pass markers
                target_p = papers[(ref_indices[0] - 1) if ref_indices else 0]
                if target_p.get("abstract") and target_p.get("modules"):
                    sent = target_p["abstract"].split(".")[0] + "."
            plan.append((
                "用户希望识别句子中两个学术概念的语义关系，调用底层 SciERC 专家抽取工具并过 3 道防编造校验。",
                "extract_sci_relation",
                {"sentence": sent},
            ))

    # 2. Library listing
    if any(k in low for k in ("有哪些论文", "论文清单", "几篇论文", "列出论文", "论文库里", "list papers")):
        if "list_library_papers" in enabled:
            plan.append((
                "先查看当前已勾选的论文库清单、编号与全文索引状态。",
                "list_library_papers",
                {},
            ))

    # 3. Comparison matrix
    if any(k in low for k in ("对比", "比较", "区别", "差异", "优缺点", "怎么选", "取舍", "表格", "矩阵", "compare", "versus", "vs")):
        if "compare_selected_papers" in enabled:
            plan.append((
                f"用户需要横向比较{coref_note or '已选论文'}，调用对比矩阵工具对齐痛点、方法、指标与局限。",
                "compare_selected_papers",
                {"paper_indices": ref_indices, "aspect": "all"},
            ))

    # 4. Research gaps & innovation ideas
    if any(k in low for k in ("创新点", "研究空白", "gap", "idea", "切入点", "怎么改", "怎么结合", "发论文", "选题")):
        if "mine_research_gaps" in enabled:
            if not plan and "search_paper_sections" in enabled:
                plan.append((
                    f"先检索{coref_note or '各论文'}的局限性章节，收集真实证据支撑创新点提炼。",
                    "search_paper_sections",
                    {"query": message, "paper_indices": ref_indices, "section_category": "limitations", "top_k": 5},
                ))
            plan.append((
                f"基于论文演进与共性局限{coref_note}，调用创新点挖掘工具生成带评分和消融清单的提案。",
                "mine_research_gaps",
                {"paper_indices": ref_indices, "user_focus": ""},
            ))

    # 5. Writing deliverables (PPT / Proposal / Related Work)
    if any(k in low for k in ("ppt", "幻灯片", "汇报大纲", "组会", "答辩")):
        if "generate_writing_asset" in enabled:
            atype = "slides_defense" if "答辩" in low else "slides_meeting"
            plan.append((
                f"用户需要{'开题答辩' if atype == 'slides_defense' else '组会精读'}演示文稿，调用文稿工具生成分页 PPT 大纲与演讲备注。",
                "generate_writing_asset",
                {"asset_type": atype},
            ))
    elif any(k in low for k in ("开题报告", "proposal", "研究计划")):
        if "generate_writing_asset" in enabled:
            plan.append((
                "用户需要结构化开题报告，调用文稿工具整合背景、文献对比、创新方案与 12 周进度表。",
                "generate_writing_asset",
                {"asset_type": "proposal"},
            ))
    elif any(k in low for k in ("综述", "related work", "文献回顾")):
        if "generate_writing_asset" in enabled:
            atype = "related_work_en" if any(k in low for k in ("英文", "english", "sci", "en")) else "related_work_zh"
            plan.append((
                f"用户请求撰写{'英文' if atype.endswith('en') else '中文'} Related Work，调用综述工具并打包 BibTeX。",
                "generate_writing_asset",
                {"asset_type": atype},
            ))

    # 6. Live arXiv retrieval
    if any(k in low for k in ("arxiv", "补搜", "最新论文", "搜几篇", "联网搜", "找相关论文", "拓展阅读")):
        if "search_arxiv_papers" in enabled:
            m_cnt = re.search(r"(\d+)\s*篇", message)
            cnt = int(m_cnt.group(1)) if m_cnt else 3
            q = _extract_arxiv_query(message, papers)
            plan.append((
                f"用户希望拓展最新文献，调用 arXiv 联网检索工具查询「{q}」（返回 {min(max(cnt,1),6)} 篇）。",
                "search_arxiv_papers",
                {"query": q, "max_results": min(max(cnt, 1), 6)},
            ))

    # Default grounded section retrieval
    if not plan:
        sec_cat = _detect_section_filter(message)
        if "search_paper_sections" in enabled:
            plan.append((
                f"在论文库中按章节定位与问题最相关的原话片段{coref_note}" + (f"（优先过滤 `{sec_cat}` 章节）" if sec_cat != "all" else "") + "。",
                "search_paper_sections",
                {"query": message, "paper_indices": ref_indices, "section_category": sec_cat, "top_k": 5},
            ))
        elif "list_library_papers" in enabled:
            plan.append(("章节检索工具已关闭，先读取论文库摘要总览进行回答。", "list_library_papers", {}))

    return plan[:3]


def _compose_offline_answer(
    message: str,
    step_records: List[Dict[str, Any]],
    papers: List[Dict[str, Any]],
    disabled_hints: List[str],
) -> str:
    parts: List[str] = []
    for st in step_records:
        tname = st["tool"]
        res = st["_raw"]
        if not res.get("ok"):
            parts.append(f"### {st['tool_zh']}\n- {res.get('observation', '执行未成功')}")
            continue
        if tname == "list_library_papers":
            parts.append("### 当前参与对话的论文清单\n" + "\n".join(f"- {ln}" for ln in res["observation"].splitlines()))
        elif tname == "compare_selected_papers":
            cites = res.get("paper_indices", [])
            parts.append(
                f"### 横向对比矩阵（覆盖 {', '.join(f'[{c}]' for c in cites)}）\n\n"
                + res["markdown_table"]
                + "\n\n- **追问建议**：你可以继续说「展开第 1 篇和第 2 篇的方法细节」或「基于这些局限帮我挖开题创新点」。"
            )
        elif tname == "search_paper_sections":
            evs = res.get("evidences") or []
            _generic_secs = {"中文速读摘要 (TL;DR)", "原始摘要 (Abstract)", "摘要"}
            if len(step_records) == 1:
                blocks = [f"围绕 **「{message}」**，定位到以下文献依据："]
                for e in evs:
                    clean_txt = re.sub(r"\s*\n+\s*", "；", (e.get("text") or "").strip())
                    sec = (e.get("section") or "").strip()
                    sec_part = f"（{sec}）" if sec and sec not in _generic_secs else ""
                    blocks.append(f"**[{e['cite']}]《{e['title']}》**{sec_part}\n{clean_txt}")
                blocks.append("> 在右上角点击「模型 API」接入在线大模型后，可进行更深入的语义综合与对比改写。")
                parts.append("\n\n".join(blocks))
            else:
                brief_rows = []
                for e in evs[:3]:
                    clean_txt = re.sub(r"\s*\n+\s*", "；", (e.get("text") or "").strip())[:130]
                    sec = (e.get("section") or "").strip()
                    sec_part = f"（{sec}）" if sec and sec not in _generic_secs else ""
                    brief_rows.append(f"- **[{e['cite']}]**{sec_part}：{clean_txt}…")
                parts.append("### 检索到的关键证据\n" + "\n".join(brief_rows))
        elif tname == "mine_research_gaps":
            parts.append("### 共性空白与创新点建议\n\n" + res["observation"])
        elif tname == "search_arxiv_papers":
            items = res.get("arxiv_candidates") or []
            if items:
                parts.append(
                    f"### arXiv 实时检索结果（共 {len(items)} 篇）\n"
                    f"已为你检索到与 `{res.get('query_used','')}` 相关的最新真实论文，**点击下方卡片中的「一键入库」即可直接加入左侧论文库并参与后续问答与综述**。"
                )
            else:
                parts.append(f"### arXiv 检索结果\n{res.get('observation')}")
        elif tname == "extract_sci_relation":
            tr = res.get("extracted_triple") or {}
            badge = "✓ 通过 3 道防编造检查" if tr.get("verified") else "✕ 校验未通过"
            parts.append(
                f"### 专家模型关系抽取结果（{tr.get('engine_used','')}）\n"
                f"- **三元组**：`{tr.get('head','')}` — **{tr.get('relation_zh','')} (`{tr.get('relation','')}`)** → `{tr.get('tail','')}`\n"
                f"- **核验状态**：{badge}\n"
                f"- *提示：如需测试任意英文句，直接发送 `抽关系: In this work, [[ 方法A ]] improves << 任务B >>.`*"
            )
        elif tname == "generate_writing_asset":
            art = res.get("artifact") or {}
            parts.append(
                f"### 已生成：{art.get('label', '文稿')}\n"
                f"共 **{len(art.get('markdown', '')):,}** 字符，点击下方按钮可直接**全屏预览、复制或下载 `{art.get('filename', 'export.md')}`**。\n\n"
                f"```markdown\n{art.get('markdown', '')[:560]}\n…\n```"
            )

    if disabled_hints:
        parts.append(f"> 提示：相关工具（{'、'.join(disabled_hints)}）当前在工具箱中处于关闭状态，如需启用请展开上方「工具箱」勾选。")
    if not parts:
        return "当前工具箱中未启用可用工具，请至少勾选 1 个工具后再提问。"
    return "\n\n".join(parts)


def _call_llm_messages(messages: List[Dict[str, str]], max_tokens: int = 1100, temperature: float = 0.2) -> Tuple[str, str]:
    headers = {"Content-Type": "application/json"}
    if ENGINE_CONFIG.api_key and ENGINE_CONFIG.api_key != "EMPTY":
        headers["Authorization"] = f"Bearer {ENGINE_CONFIG.api_key}"
    payload = {
        "model": ENGINE_CONFIG.model_name,
        "messages": messages,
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
    text = resp.json()["choices"][0]["message"]["content"].strip()
    active = ENGINE_CONFIG.resolve_active_mode()
    tag = "vLLM FP8 (本地)" if active == "vllm" else ENGINE_CONFIG.model_name
    return text, tag


def _verify_citations(text: str, paper_count: int) -> Dict[str, Any]:
    nums = sorted({int(m.group(1)) for m in re.finditer(r"\[(\d{1,2})\]", text or "")})
    valid = [n for n in nums if 1 <= n <= paper_count]
    invalid = [n for n in nums if n < 1 or n > paper_count]
    return {"cited": nums, "valid": valid, "invalid": invalid, "ok": len(invalid) == 0}


def run_research_chat(
    message: str,
    session_id: Optional[str] = None,
    paper_ids: Optional[List[str]] = None,
    enabled_tools: Optional[List[str]] = None,
    max_steps: int = 3,
) -> Dict[str, Any]:
    """Execute one turn of the multi-turn tool-calling research agent."""
    t_all = time.perf_counter()
    user_msg = (message or "").strip()
    if not user_msg:
        return {"ok": False, "error": "请输入你的问题或科研指令。"}

    papers = LIBRARY.get_target_papers(paper_ids)
    if not papers and "arxiv" not in user_msg.lower() and "[[" not in user_msg:
        return {"ok": False, "error": "当前论文库为空，请先导入论文或载入主题论文包（也可直接让我联网搜 arXiv）。"}

    sid, sess = SESSION_STORE.get_or_create(session_id)
    if enabled_tools is None:
        enabled = {name for name, tool in TOOL_REGISTRY.items() if tool.default_enabled}
    else:
        enabled = {name for name in enabled_tools if name in TOOL_REGISTRY}

    ctx = {"papers": papers, "user_message": user_msg, "session_id": sid}
    steps: List[Dict[str, Any]] = []
    evidences: List[Dict[str, Any]] = []
    arxiv_candidates: List[Dict[str, Any]] = []
    artifacts: List[Dict[str, Any]] = []
    extracted_triple: Optional[Dict[str, Any]] = None
    touched_indices: List[int] = []
    engine_used = "离线 ReAct 规划器 (真实工具调用)"

    def _exec_tool(thought: str, tool_name: str, params: Dict[str, Any]) -> Dict[str, Any]:
        nonlocal extracted_triple
        tool = TOOL_REGISTRY[tool_name]
        t0 = time.perf_counter()
        try:
            raw = tool.call(params or {}, ctx)
        except Exception as exc:
            raw = {"ok": False, "summary": f"工具执行异常：{exc}", "observation": str(exc)}
        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        rec = {
            "step": len(steps) + 1,
            "thought": thought,
            "tool": tool.name,
            "tool_zh": tool.name_zh,
            "params": params or {},
            "ok": bool(raw.get("ok")),
            "summary": raw.get("summary", ""),
            "observation_preview": str(raw.get("observation", ""))[:500],
            "ms": ms,
            "_raw": raw,
        }
        steps.append(rec)
        for ev in raw.get("evidences") or []:
            evidences.append(ev)
        for cand in raw.get("arxiv_candidates") or []:
            arxiv_candidates.append(cand)
        if raw.get("artifact"):
            artifacts.append(raw["artifact"])
        if raw.get("extracted_triple"):
            extracted_triple = raw["extracted_triple"]
        for idx in raw.get("paper_indices") or []:
            if idx not in touched_indices:
                touched_indices.append(idx)
        return rec

    final_answer = ""
    active_mode = ENGINE_CONFIG.resolve_active_mode()

    if active_mode != "demo" and enabled:
        tool_specs = [TOOL_REGISTRY[n].schema_dict() for n in TOOL_REGISTRY if n in enabled]
        paper_brief = "\n".join(
            f"[{i}] {p.get('title_zh') or p.get('title')} ({p.get('year','')}, {p.get('venue','')})"
            for i, p in enumerate(papers, start=1)
        )
        sys_prompt = (
            "你是 SciGraph 科研助手 Agent（参考 ModelScope-Agent 工具调用范式）。\n"
            "你必须严格依据工具返回的论文原文与结构化数据回答，用 [1]、[2] 标注引用编号，严禁编造论文或超出范围的编号。\n"
            f"当前论文库共 {len(papers)} 篇：\n{paper_brief or '(空)'}\n\n"
            f"可用工具列表 (JSON Schema)：\n{json.dumps(tool_specs, ensure_ascii=False)}\n\n"
            "每一步请只输出一个 JSON 对象（不要额外解释）：\n"
            '1) 若需调用工具：{"thought": "简短中文思考", "action": "工具名", "action_input": {参数}}\n'
            '2) 若信息已足够直接作答：{"thought": "简短中文总结思考", "final_answer": "清晰、通俗、带 [1][2] 引用的 Markdown 中文回答"}'
        )
        msgs: List[Dict[str, str]] = [{"role": "system", "content": sys_prompt}]
        for hist in sess["messages"][-8:]:
            msgs.append({"role": hist["role"], "content": hist["content"][:900]})
        msgs.append({"role": "user", "content": user_msg})

        try:
            for _ in range(max(1, min(max_steps, 4))):
                raw_out, tag = _call_llm_messages(msgs, max_tokens=1150, temperature=0.2)
                engine_used = f"{tag} · ReAct Agent"
                parsed = _parse_json_loose(raw_out)
                if not parsed:
                    final_answer = raw_out
                    break
                if parsed.get("final_answer"):
                    final_answer = str(parsed["final_answer"]).strip()
                    break
                action = str(parsed.get("action") or "").strip()
                if action in enabled:
                    action_input = parsed.get("action_input") if isinstance(parsed.get("action_input"), dict) else {}
                    thought = str(parsed.get("thought") or f"调用 {TOOL_REGISTRY[action].name_zh} 获取依据。")
                    rec = _exec_tool(thought, action, action_input)
                    msgs.append({"role": "assistant", "content": raw_out})
                    msgs.append({
                        "role": "user",
                        "content": f"[Tool Observation · {action} ({rec['ms']} ms)]\n{rec['_raw'].get('observation', '')[:2600]}\n\n请基于以上工具结果继续决定下一步，或直接给出 final_answer。",
                    })
                else:
                    final_answer = raw_out
                    break
            if not final_answer and steps:
                msgs.append({"role": "user", "content": "请立即汇总所有工具结果，直接输出带 [1][2] 引用的中文 Markdown 最终回答（不要再调工具）。"})
                final_answer, tag = _call_llm_messages(msgs, max_tokens=1250, temperature=0.2)
                engine_used = f"{tag} · ReAct Agent"
        except Exception:
            # Clean fallback to deterministic ReAct planner when upstream API times out
            steps.clear()
            evidences.clear()
            arxiv_candidates.clear()
            artifacts.clear()
            extracted_triple = None
            touched_indices.clear()
            final_answer = ""

    if not final_answer:
        disabled_hints = []
        low = user_msg.lower()
        if "arxiv" in low and "search_arxiv_papers" not in enabled:
            disabled_hints.append("联网搜 arXiv")
        if any(k in low for k in ("对比", "比较", "compare")) and "compare_selected_papers" not in enabled:
            disabled_hints.append("多篇横向对比")
        if any(k in low for k in ("ppt", "开题报告", "综述", "related work")) and "generate_writing_asset" not in enabled:
            disabled_hints.append("生成综述/开题/PPT大纲")
        if any(k in low for k in ("创新点", "空白", "gap", "idea")) and "mine_research_gaps" not in enabled:
            disabled_hints.append("创新点与空白挖掘")

        plan = _plan_offline_steps(user_msg, papers, sess["last_paper_indices"], enabled)
        for thought, tname, tparams in plan:
            _exec_tool(thought, tname, tparams)
        final_answer = _compose_offline_answer(user_msg, steps, papers, disabled_hints)

    # Deduplicate evidences cleanly while preserving order
    dedup_ev: List[Dict[str, Any]] = []
    seen_ev = set()
    for ev in evidences:
        k = (ev.get("cite"), ev.get("section"), str(ev.get("text", ""))[:50])
        if k not in seen_ev:
            seen_ev.add(k)
            dedup_ev.append(ev)

    cite_check = _verify_citations(final_answer, len(papers))
    public_steps = [{k: v for k, v in s.items() if k != "_raw"} for s in steps]
    turn_index = SESSION_STORE.append_turn(sid, user_msg, final_answer, touched_indices or cite_check["valid"])
    total_ms = round((time.perf_counter() - t_all) * 1000.0, 1)

    return {
        "ok": True,
        "session_id": sid,
        "turn": turn_index,
        "answer_md": final_answer,
        "steps": public_steps,
        "evidences": dedup_ev[:8],
        "arxiv_candidates": arxiv_candidates[:6],
        "artifacts": artifacts,
        "extracted_triple": extracted_triple,
        "citation_check": cite_check,
        "remembered_papers": touched_indices or sess["last_paper_indices"],
        "engine_used": engine_used,
        "ms": total_ms,
    }


def _stream_llm_messages(
    messages: List[Dict[str, str]],
    max_tokens: int = 1250,
    temperature: float = 0.2,
) -> Iterator[Tuple[str, str]]:
    """Stream OpenAI-compatible chat completions, forwarding reasoning and answer deltas verbatim."""
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if ENGINE_CONFIG.api_key and ENGINE_CONFIG.api_key != "EMPTY":
        headers["Authorization"] = f"Bearer {ENGINE_CONFIG.api_key}"
    payload = {
        "model": ENGINE_CONFIG.model_name,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
    }
    resp = requests.post(
        ENGINE_CONFIG.api_url,
        headers=headers,
        json=payload,
        timeout=max(ENGINE_CONFIG.timeout_s, 90.0),
        stream=True,
    )
    resp.raise_for_status()
    resp.encoding = "utf-8"
    try:
        ctype = (resp.headers.get("Content-Type") or "").lower()
        if "text/event-stream" not in ctype and "stream" not in ctype:
            # Handle proxies/endpoints that ignore stream=true and reply with plain JSON
            data = resp.json()
            msg = (data.get("choices") or [{}])[0].get("message") or {}
            reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
            content = msg.get("content") or ""
            if reasoning:
                yield ("thought", str(reasoning))
            if content:
                yield ("delta", str(content))
            return
        for raw_line in resp.iter_lines(decode_unicode=True):
            if not raw_line:
                continue
            line = raw_line.strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if not body or body == "[DONE]":
                if body == "[DONE]":
                    break
                continue
            try:
                chunk = json.loads(body)
            except Exception:
                continue
            choices = chunk.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            reasoning = delta.get("reasoning_content") or delta.get("reasoning")
            if reasoning:
                yield ("thought", str(reasoning))
            text = delta.get("content")
            if text:
                yield ("delta", str(text))
    finally:
        resp.close()


def run_research_chat_stream(
    message: str,
    session_id: Optional[str] = None,
    paper_ids: Optional[List[str]] = None,
    enabled_tools: Optional[List[str]] = None,
    max_steps: int = 3,
) -> Iterator[Dict[str, Any]]:
    """Yield truthful real-time SSE events for one multi-turn research agent turn."""
    t_all = time.perf_counter()
    user_msg = (message or "").strip()
    if not user_msg:
        yield {"type": "error", "error": "请输入你的问题或科研指令。"}
        return

    papers = LIBRARY.get_target_papers(paper_ids)
    if not papers and "arxiv" not in user_msg.lower() and "[[" not in user_msg:
        yield {"type": "error", "error": "当前论文库为空，请先导入论文或载入主题论文包（也可直接让我联网搜 arXiv）。"}
        return

    sid, sess = SESSION_STORE.get_or_create(session_id)
    if enabled_tools is None:
        enabled = {name for name, tool in TOOL_REGISTRY.items() if tool.default_enabled}
    else:
        enabled = {name for name in enabled_tools if name in TOOL_REGISTRY}

    ctx = {"papers": papers, "user_message": user_msg, "session_id": sid}
    steps: List[Dict[str, Any]] = []
    evidences: List[Dict[str, Any]] = []
    arxiv_candidates: List[Dict[str, Any]] = []
    artifacts: List[Dict[str, Any]] = []
    extracted_triple: Optional[Dict[str, Any]] = None
    touched_indices: List[int] = []
    reasoning_parts: List[str] = []
    engine_used = "离线 ReAct 规划器 (真实工具调用)"

    def _exec_tool(thought: str, tool_name: str, params: Dict[str, Any]) -> Dict[str, Any]:
        nonlocal extracted_triple
        tool = TOOL_REGISTRY[tool_name]
        t0 = time.perf_counter()
        try:
            raw = tool.call(params or {}, ctx)
        except Exception as exc:
            raw = {"ok": False, "summary": f"工具执行异常：{exc}", "observation": str(exc)}
        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        rec = {
            "step": len(steps) + 1,
            "thought": thought,
            "tool": tool.name,
            "tool_zh": tool.name_zh,
            "params": params or {},
            "ok": bool(raw.get("ok")),
            "summary": raw.get("summary", ""),
            "observation_preview": str(raw.get("observation", ""))[:500],
            "ms": ms,
            "_raw": raw,
        }
        steps.append(rec)
        for ev in raw.get("evidences") or []:
            evidences.append(ev)
        for cand in raw.get("arxiv_candidates") or []:
            arxiv_candidates.append(cand)
        if raw.get("artifact"):
            artifacts.append(raw["artifact"])
        if raw.get("extracted_triple"):
            extracted_triple = raw["extracted_triple"]
        for idx in raw.get("paper_indices") or []:
            if idx not in touched_indices:
                touched_indices.append(idx)
        return rec

    final_parts: List[str] = []
    streamed_any_delta = False
    active_mode = ENGINE_CONFIG.resolve_active_mode()
    model_tag = "vLLM FP8 (本地)" if active_mode == "vllm" else ENGINE_CONFIG.model_name

    if active_mode != "demo" and enabled:
        tool_specs = [TOOL_REGISTRY[n].schema_dict() for n in TOOL_REGISTRY if n in enabled]
        paper_brief = "\n".join(
            f"[{i}] {p.get('title_zh') or p.get('title')} ({p.get('year','')}, {p.get('venue','')})"
            for i, p in enumerate(papers, start=1)
        )
        sys_prompt = (
            "你是 SciGraph 科研助手 Agent（参考 ModelScope-Agent 工具调用范式）。\n"
            "你必须严格依据工具返回的论文原文与结构化数据回答，用 [1]、[2] 标注引用编号，严禁编造论文或超出范围的编号。\n"
            f"当前论文库共 {len(papers)} 篇：\n{paper_brief or '(空)'}\n\n"
            f"可用工具列表 (JSON Schema)：\n{json.dumps(tool_specs, ensure_ascii=False)}\n\n"
            "在规划阶段，请只输出一个 JSON 对象（不要额外解释）：\n"
            '1) 若需调用工具：{"thought": "简短中文思考", "action": "工具名", "action_input": {参数}}\n'
            '2) 若信息已足够可以开始撰写回答：{"thought": "简短中文总结思考", "ready_to_answer": true}'
        )
        msgs: List[Dict[str, str]] = [{"role": "system", "content": sys_prompt}]
        for hist in sess["messages"][-8:]:
            msgs.append({"role": hist["role"], "content": hist["content"][:900]})
        msgs.append({"role": "user", "content": user_msg})

        need_stream_synthesis = True
        try:
            for _ in range(max(1, min(max_steps, 4))):
                yield {"type": "status", "label": "正在分析问题并规划检索步骤…"}
                raw_out, tag = _call_llm_messages(msgs, max_tokens=700, temperature=0.15)
                model_tag = tag
                engine_used = f"{tag} · ReAct Agent"
                parsed = _parse_json_loose(raw_out)
                if not parsed:
                    final_parts.append(raw_out)
                    streamed_any_delta = True
                    yield {"type": "delta", "delta": raw_out}
                    need_stream_synthesis = False
                    break
                plan_thought = str(parsed.get("thought") or "").strip()
                if parsed.get("ready_to_answer"):
                    if plan_thought:
                        if reasoning_parts:
                            reasoning_parts.append("\n")
                            yield {"type": "thought", "delta": "\n"}
                        reasoning_parts.append(plan_thought)
                        yield {"type": "thought", "delta": plan_thought}
                    break
                if parsed.get("final_answer"):
                    ans = str(parsed["final_answer"]).strip()
                    if plan_thought:
                        reasoning_parts.append(plan_thought)
                        yield {"type": "thought", "delta": plan_thought}
                    final_parts.append(ans)
                    streamed_any_delta = True
                    yield {"type": "delta", "delta": ans}
                    need_stream_synthesis = False
                    break
                action = str(parsed.get("action") or "").strip()
                if action in enabled:
                    action_input = parsed.get("action_input") if isinstance(parsed.get("action_input"), dict) else {}
                    tool_obj = TOOL_REGISTRY[action]
                    thought = plan_thought or f"调用 {tool_obj.name_zh} 获取依据。"
                    yield {
                        "type": "step_start",
                        "step": len(steps) + 1,
                        "tool": action,
                        "tool_zh": tool_obj.name_zh,
                        "thought": thought,
                    }
                    rec = _exec_tool(thought, action, action_input)
                    yield {"type": "step", "step": {k: v for k, v in rec.items() if k != "_raw"}}
                    msgs.append({"role": "assistant", "content": raw_out})
                    msgs.append({
                        "role": "user",
                        "content": f"[Tool Observation · {action} ({rec['ms']} ms)]\n{rec['_raw'].get('observation', '')[:2600]}\n\n请基于以上工具结果继续决定下一步，或输出 {{\"thought\":\"...\",\"ready_to_answer\":true}}。",
                    })
                else:
                    final_parts.append(raw_out)
                    streamed_any_delta = True
                    yield {"type": "delta", "delta": raw_out}
                    need_stream_synthesis = False
                    break

            if need_stream_synthesis:
                yield {"type": "status", "label": "正在结合文献依据实时生成回答…"}
                synth_msgs = list(msgs)
                synth_msgs.append({
                    "role": "user",
                    "content": "现在请直接输出清晰、通俗、严格忠于上述文献依据的中文 Markdown 最终回答，使用 [1]、[2] 标注引用编号；不要输出 JSON 外壳。",
                })
                engine_used = f"{model_tag} · ReAct Agent"
                for kind, piece in _stream_llm_messages(synth_msgs, max_tokens=1350, temperature=0.2):
                    if kind == "thought":
                        reasoning_parts.append(piece)
                        yield {"type": "thought", "delta": piece}
                    elif kind == "delta":
                        streamed_any_delta = True
                        final_parts.append(piece)
                        yield {"type": "delta", "delta": piece}
        except Exception as exc:
            if streamed_any_delta:
                note = f"\n\n> 生成过程中上游接口连接中断：{exc}"
                final_parts.append(note)
                yield {"type": "delta", "delta": note}
            else:
                steps.clear()
                evidences.clear()
                arxiv_candidates.clear()
                artifacts.clear()
                extracted_triple = None
                touched_indices.clear()
                reasoning_parts.clear()
                final_parts.clear()
                engine_used = "离线 ReAct 规划器 (真实工具调用)"
                yield {"type": "reset"}

    final_answer = "".join(final_parts).strip()
    if not final_answer:
        disabled_hints = []
        low = user_msg.lower()
        if "arxiv" in low and "search_arxiv_papers" not in enabled:
            disabled_hints.append("联网搜 arXiv")
        if any(k in low for k in ("对比", "比较", "compare")) and "compare_selected_papers" not in enabled:
            disabled_hints.append("多篇横向对比")
        if any(k in low for k in ("ppt", "开题报告", "综述", "related work")) and "generate_writing_asset" not in enabled:
            disabled_hints.append("生成综述/开题/PPT大纲")
        if any(k in low for k in ("创新点", "空白", "gap", "idea")) and "mine_research_gaps" not in enabled:
            disabled_hints.append("创新点与空白挖掘")

        plan = _plan_offline_steps(user_msg, papers, sess["last_paper_indices"], enabled)
        for thought, tname, tparams in plan:
            tool_obj = TOOL_REGISTRY[tname]
            yield {
                "type": "step_start",
                "step": len(steps) + 1,
                "tool": tname,
                "tool_zh": tool_obj.name_zh,
                "thought": thought,
            }
            rec = _exec_tool(thought, tname, tparams)
            yield {"type": "step", "step": {k: v for k, v in rec.items() if k != "_raw"}}
        final_answer = _compose_offline_answer(user_msg, steps, papers, disabled_hints)
        yield {"type": "delta", "delta": final_answer}

    dedup_ev: List[Dict[str, Any]] = []
    seen_ev = set()
    for ev in evidences:
        k = (ev.get("cite"), ev.get("section"), str(ev.get("text", ""))[:50])
        if k not in seen_ev:
            seen_ev.add(k)
            dedup_ev.append(ev)

    cite_check = _verify_citations(final_answer, len(papers))
    public_steps = [{k: v for k, v in s.items() if k != "_raw"} for s in steps]
    turn_index = SESSION_STORE.append_turn(sid, user_msg, final_answer, touched_indices or cite_check["valid"])
    total_ms = round((time.perf_counter() - t_all) * 1000.0, 1)

    yield {
        "type": "done",
        "payload": {
            "ok": True,
            "session_id": sid,
            "turn": turn_index,
            "answer_md": final_answer,
            "reasoning": "".join(reasoning_parts).strip(),
            "steps": public_steps,
            "evidences": dedup_ev[:8],
            "arxiv_candidates": arxiv_candidates[:6],
            "artifacts": artifacts,
            "extracted_triple": extracted_triple,
            "citation_check": cite_check,
            "remembered_papers": touched_indices or sess["last_paper_indices"],
            "engine_used": engine_used,
            "ms": total_ms,
        },
    }


def reset_research_session(session_id: str) -> Dict[str, Any]:
    SESSION_STORE.reset(session_id)
    return {"ok": True}
