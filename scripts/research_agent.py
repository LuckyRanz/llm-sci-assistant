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
    from .hybrid_retriever import HYBRID_RETRIEVER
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
    from hybrid_retriever import HYBRID_RETRIEVER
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

    def openai_tool_spec(self) -> Dict[str, Any]:
        """Standard OpenAI / Qwen2.5 / DeepSeek / vLLM / llama.cpp Function Calling schema."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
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

        # Prepare title_zh field expected by HYBRID_RETRIEVER while preserving title_en
        for c in chunks:
            c.setdefault("title_zh", c["title"])
        hybrid_res = HYBRID_RETRIEVER.search(
            query=query,
            chunks=chunks,
            top_k=top_k,
            mode="hybrid_rerank",
            diversify_by_cite=True,
        )
        chosen: List[Dict[str, Any]] = hybrid_res["results"]
        seen_cites = {c["cite"] for c in chosen}
        obs_lines = [
            f"[{c['cite']}]《{c['title']}》· {c['section']}（BM25#{c.get('bm25_rank','-')}/Dense#{c.get('dense_rank','-')}→Rerank#{c.get('rank','-')}）：{c['text']}"
            for c in chosen
        ]
        return {
            "ok": True,
            "summary": f"四阶混合检索+重排定位到 {len(chosen)} 条章节证据，覆盖 {sorted(seen_cites)} 号论文（{hybrid_res['ms']} ms）",
            "observation": "\n".join(obs_lines),
            "evidences": chosen,
            "paper_indices": sorted(seen_cites),
            "retrieval_backends": hybrid_res.get("backends", {}),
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
    description = "Call the domain-specialized SciERC 7-relation extractor on EITHER a raw unmarked scientific sentence/paragraph (end-to-end multi-triple graph extraction) OR a marked sentence with [[head]] and <<tail>>, verified by 3-gate anti-hallucination guardrails."
    plain_desc = "对任意无标记英文科研句/摘要段端到端抽取全部 7 类学术关系三元组，并过 3 道原文防编造检查"
    parameters = {
        "type": "object",
        "properties": {
            "sentence": {"type": "string", "description": "Raw unmarked scientific sentence/paragraph OR marked sentence with [[head]] and <<tail>>."},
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
            return {"ok": False, "summary": "未能抽出有效科研三元组", "observation": res.get("error", "请输入完整的英文科研句子或段落。")}
        all_triples = res.get("triples")
        if all_triples == [] and res.get("mode") == "e2e_unmarked_multi_triple":
            return {"ok": True, "summary": "片段中未抽取到目标关系", "observation": '{"triples": [], "verified": true}'}
        passed = bool((res.get("audit") or {}).get("passed"))
        verdict = "3 道防编造校验全部通过" if passed else "部分异常已拦截过滤"
        if isinstance(all_triples, list) and len(all_triples) > 1:
            enriched = [
                {
                    "head": t["head"],
                    "relation": t["relation"],
                    "relation_zh": RELATION_MAP.get(t["relation"], {}).get("zh", t["relation"]),
                    "tail": t["tail"],
                }
                for t in all_triples
            ]
            preview = "；".join(f"{x['head']} —[{x['relation_zh']}]→ {x['tail']}" for x in enriched[:4])
            return {
                "ok": True,
                "summary": f"端到端无标注抽取共 {len(enriched)} 条关系：{preview}（{verdict}）",
                "observation": json.dumps({"triples": enriched, "verified": passed, "engine": res.get("engine_used")}, ensure_ascii=False),
                "extracted_triple": {**enriched[0], "all_triples": enriched, "verified": passed, "engine_used": res.get("engine_used", "")},
            }
        triple = res.get("result") or {}
        rel = triple.get("relation", "")
        rel_zh = RELATION_MAP.get(rel, {}).get("zh", rel)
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


def _detect_premise_mismatch(message: str, papers: List[Dict[str, Any]]) -> Optional[str]:
    """Detect out-of-library topics or cross-paper false-premise traps for grounded abstention."""
    if not papers:
        return None
    low = message.lower()
    corpus_blob = " ".join(
        f"{p.get('title','')} {p.get('title_zh','')} {p.get('abstract','')} {p.get('datasets','')} "
        f"{p.get('metrics','')} {p.get('method','')} {' '.join(p.get('modules') or [])}"
        for p in papers
    ).lower()

    # 1) Completely out-of-library scientific domains/benchmarks
    ood_probes = [
        ("alphafold", "蛋白质结构预测 / AlphaFold"),
        ("蛋白质折叠", "蛋白质折叠"),
        ("基因测序", "基因测序"),
        ("crispr", "CRISPR 基因编辑"),
        ("超导量子比特", "超导量子计算"),
        ("区块链共识", "区块链共识"),
        ("自动驾驶激光雷达", "自动驾驶激光雷达点云"),
        ("imagenet-22k", "ImageNet-22K"),
        ("coco目标检测", "COCO 目标检测"),
    ]
    for kw, label in ood_probes:
        if kw in low and kw not in corpus_blob:
            return (
                f"⚠️ **无证据拒答提示（防编造护栏）**：当前入库的 {len(papers)} 篇文献均未涉及 **「{label}」** "
                "相关实验或指标，因此无法给出该项数值（严禁编造原文不存在的数据）。"
            )

    # 2) Cross-paper false-premise attribution (e.g., asking for Paper A's score on Paper B's exclusive domain dataset)
    exclusive_markers = [
        ("aviris", "AVIRIS 高光谱遥感数据集"),
        ("psnr", "PSNR 峰值信噪比"),
        ("新疆", "新疆风电场实测风速数据"),
        ("tvf-emd", "TVF-EMD 时变滤波模态分解"),
        ("haar", "Haar 小波子带重建"),
        ("sstv", "SSTV 空谱总变分"),
        ("pagedattention", "PagedAttention 分页注意力"),
        ("nf4", "4-bit NormalFloat (NF4)"),
        ("litqa2", "LitQA2 文献问答基准"),
        ("ccsds", "CCSDS 星载压缩标准"),
    ]
    explicit_refs, _ = _extract_referenced_indices(message, papers, [])
    # Only flag false premise when user asks about a SINGLE specific paper that lacks a domain marker present elsewhere
    if len(explicit_refs) == 1 and not any(k in low for k in ("对比", "比较", "区别", "差异", "结合", "vs", "compare")):
        p_idx = explicit_refs[0]
        p = papers[p_idx - 1]
        p_blob = (
            f"{p.get('title','')} {p.get('title_zh','')} {p.get('abstract','')} {p.get('datasets','')} "
            f"{p.get('metrics','')} {p.get('method','')} {' '.join(p.get('modules') or [])} {' '.join(p.get('limitations') or [])}"
        ).lower()
        for kw, kw_label in exclusive_markers:
            if kw in low and kw not in p_blob:
                actual_owners = [
                    f"[{j}]《{op.get('title_zh') or op.get('title','')}》"
                    for j, op in enumerate(papers, start=1)
                    if kw in f"{op.get('title','')} {op.get('abstract','')} {op.get('datasets','')} {op.get('metrics','')} {op.get('method','')}".lower()
                ]
                owner_note = f"（该内容实际出自 {', '.join(actual_owners)}）" if actual_owners else "（当前论文库中无此关联实验）"
                return (
                    f"⚠️ **前提纠偏与防幻觉拦截**：文献 **[{p_idx}]《{p.get('title_zh') or p.get('title','')}》** "
                    f"并未研究或评测 **「{kw_label}」**{owner_note}，不能张冠李戴编造其在该任务上的指标。"
                )
    return None


def _compose_offline_answer(
    message: str,
    step_records: List[Dict[str, Any]],
    papers: List[Dict[str, Any]],
    disabled_hints: List[str],
) -> str:
    parts: List[str] = []
    mismatch_banner = _detect_premise_mismatch(message, papers)
    if mismatch_banner:
        parts.append(mismatch_banner)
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


def _extract_think_and_clean(text: str) -> Tuple[str, str]:
    """Separate optional `<think>...</think>` reasoning block from visible content."""
    s = (text or "").strip()
    thinks = re.findall(r"<think>([\s\S]*?)</think>", s, flags=re.I)
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", s, flags=re.I).strip()
    return "\n".join(t.strip() for t in thinks if t.strip()), cleaned


def _parse_chatml_tool_calls(content: str) -> List[Dict[str, Any]]:
    """Parse Qwen2.5 / Hermes native `<tool_call>{...}</tool_call>` blocks when emitted in text."""
    calls: List[Dict[str, Any]] = []
    for idx, m in enumerate(re.finditer(r"<tool_call>\s*([\s\S]*?)\s*</tool_call>", content or "", flags=re.I)):
        obj = _parse_json_loose(m.group(1))
        if isinstance(obj, dict) and obj.get("name"):
            args = obj.get("arguments")
            if isinstance(args, str):
                args = _parse_json_loose(args) or {}
            calls.append(
                {
                    "id": f"call_chatml_{idx}_{uuid.uuid4().hex[:6]}",
                    "name": str(obj["name"]).strip(),
                    "arguments": args if isinstance(args, dict) else {},
                }
            )
    return calls


def _coalesce_consecutive_tool_messages(messages):
    out = []
    for m in messages:
        role = m.get("role")
        if role in ("tool", "user") and out and out[-1].get("role") == "tool":
            prev = dict(out[-1])
            prev["content"] = f"{prev.get('content', '')}\n\n{m.get('content', '')}".strip()
            out[-1] = prev
        else:
            out.append(dict(m))
    return out

def _call_llm_messages(messages: List[Dict[str, Any]], max_tokens: int = 1100, temperature: float = 0.2) -> Tuple[str, str]:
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
    if resp.status_code in (400, 422):
        c = _coalesce_consecutive_tool_messages(messages)
        if c != messages:
            payload['messages'] = c
            resp = requests.post(ENGINE_CONFIG.api_url, headers=headers, json=payload, timeout=max(ENGINE_CONFIG.timeout_s, 60.0))
    resp.raise_for_status()
    msg = resp.json()["choices"][0]["message"]
    text = (msg.get("content") or "").strip()
    active = ENGINE_CONFIG.resolve_active_mode()
    tag = "vLLM/Jetson (本地)" if active == "vllm" else ENGINE_CONFIG.model_name
    return text, tag


def _call_llm_with_tools(
    messages: List[Dict[str, Any]],
    openai_tools: List[Dict[str, Any]],
    max_tokens: int = 1150,
    temperature: float = 0.15,
) -> Dict[str, Any]:
    """Call OpenAI-compatible Chat Completions with native `tools` Function Calling.

    Supports:
    1. Standard `message.tool_calls` (DeepSeek-V3, Qwen2.5 on vLLM, Jetson `llama-server --jinja`)
    2. Qwen2.5 native `<tool_call>{...}</tool_call>` blocks in `content`
    3. Legacy JSON ReAct `{"thought": ..., "action": ..., "action_input": ...}` fallback
    """
    headers = {"Content-Type": "application/json"}
    if ENGINE_CONFIG.api_key and ENGINE_CONFIG.api_key != "EMPTY":
        headers["Authorization"] = f"Bearer {ENGINE_CONFIG.api_key}"

    active = ENGINE_CONFIG.resolve_active_mode()
    base_tag = "vLLM/Jetson (本地)" if active == "vllm" else ENGINE_CONFIG.model_name

    payload: Dict[str, Any] = {
        "model": ENGINE_CONFIG.model_name,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if openai_tools:
        payload["tools"] = openai_tools
        payload["tool_choice"] = "auto"

    used_native_param = bool(openai_tools)
    resp = requests.post(
        ENGINE_CONFIG.api_url,
        headers=headers,
        json=payload,
        timeout=max(ENGINE_CONFIG.timeout_s, 75.0),
    )
    if resp.status_code in (400, 422):
        c = _coalesce_consecutive_tool_messages(messages)
        if c != messages:
            payload['messages'] = c
            resp = requests.post(ENGINE_CONFIG.api_url, headers=headers, json=payload, timeout=max(ENGINE_CONFIG.timeout_s, 75.0))
    if resp.status_code in (400, 422) and used_native_param:
        # Automatic downgrade for minimal endpoints that don't implement `tools` field
        payload.pop("tools", None)
        payload.pop("tool_choice", None)
        used_native_param = False
        resp = requests.post(
            ENGINE_CONFIG.api_url,
            headers=headers,
            json=payload,
            timeout=max(ENGINE_CONFIG.timeout_s, 75.0),
        )
    resp.raise_for_status()
    msg = (resp.json().get("choices") or [{}])[0].get("message") or {}

    raw_content = str(msg.get("content") or "").strip()
    reasoning_ext = str(msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
    inline_think, clean_content = _extract_think_and_clean(raw_content)
    thought = "\n".join(x for x in (reasoning_ext, inline_think) if x).strip()

    # 1) Native OpenAI `tool_calls`
    raw_tcs = msg.get("tool_calls") or []
    parsed_calls: List[Dict[str, Any]] = []
    for idx, tc in enumerate(raw_tcs):
        fn = tc.get("function") or {}
        name = str(fn.get("name") or "").strip()
        raw_args = fn.get("arguments")
        if isinstance(raw_args, dict):
            args = raw_args
        elif isinstance(raw_args, str):
            args = _parse_json_loose(raw_args) or {}
        else:
            args = {}
        if name:
            parsed_calls.append(
                {
                    "id": str(tc.get("id") or f"call_{idx}_{uuid.uuid4().hex[:6]}"),
                    "name": name,
                    "arguments": args,
                }
            )
    if parsed_calls:
        if not thought and clean_content and not clean_content.startswith("{"):
            thought = clean_content[:240]
        return {
            "protocol": "native_function_calling",
            "tag": base_tag,
            "thought": thought,
            "tool_calls": parsed_calls,
            "content": "",
            "assistant_message": {
                "role": "assistant",
                "content": msg.get("content") or "",
                "tool_calls": raw_tcs,
            },
        }

    # 2) Qwen2.5 ChatML `<tool_call>` tags inside content
    chatml_calls = _parse_chatml_tool_calls(clean_content)
    if chatml_calls:
        prefix_thought = re.sub(r"<tool_call>[\s\S]*?</tool_call>", "", clean_content, flags=re.I).strip()
        return {
            "protocol": "chatml_tool_call",
            "tag": base_tag,
            "thought": thought or prefix_thought[:240],
            "tool_calls": chatml_calls,
            "content": "",
            "assistant_message": {"role": "assistant", "content": raw_content},
        }

    # 3) ReAct JSON fallback (`{"action": ..., "action_input": ...}`)
    obj = _parse_json_loose(clean_content)
    if isinstance(obj, dict) and (obj.get("action") or obj.get("final_answer") or obj.get("ready_to_answer")):
        j_thought = str(obj.get("thought") or thought or "").strip()
        if obj.get("action"):
            act_in = obj.get("action_input") if isinstance(obj.get("action_input"), dict) else {}
            return {
                "protocol": "json_react_fallback",
                "tag": base_tag,
                "thought": j_thought,
                "tool_calls": [
                    {
                        "id": f"call_react_{uuid.uuid4().hex[:6]}",
                        "name": str(obj["action"]).strip(),
                        "arguments": act_in,
                    }
                ],
                "content": "",
                "assistant_message": {"role": "assistant", "content": raw_content},
            }
        if obj.get("final_answer"):
            return {
                "protocol": "json_react_fallback",
                "tag": base_tag,
                "thought": j_thought,
                "tool_calls": [],
                "content": str(obj["final_answer"]).strip(),
                "assistant_message": {"role": "assistant", "content": raw_content},
            }

    return {
        "protocol": "native_function_calling" if used_native_param else "direct_chat",
        "tag": base_tag,
        "thought": thought,
        "tool_calls": [],
        "content": clean_content,
        "assistant_message": {"role": "assistant", "content": clean_content},
    }


def verify_citation_faithfulness(
    text: str,
    papers: List[Dict[str, Any]],
    evidences: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Sentence-level Citation Faithfulness & Anti-Misattribution Verifier.

    Checks:
    1. Index Validity: all `[k]` fall within `1..len(papers)`.
    2. Claim-Evidence Support: each sentence citing `[k]` shares domain tokens/concepts
       with paper `k`'s metadata or retrieved evidence chunks.
    3. Numeric Grounding: concrete metrics/decimals (e.g. `40.79`, `55.15`, `0.5109`)
       mentioned in a `[k]`-cited sentence actually appear in the cited paper(s) `[k]`.
    """
    paper_count = len(papers)
    nums = sorted({int(m.group(1)) for m in re.finditer(r"\[(\d{1,2})\]", text or "")})
    valid = [n for n in nums if 1 <= n <= paper_count]
    invalid = [n for n in nums if n < 1 or n > paper_count]

    # Build per-paper grounding text bank (1-based index)
    paper_bank: Dict[int, str] = {}
    for idx, p in enumerate(papers, start=1):
        parts = [
            str(p.get("title", "")),
            str(p.get("title_zh", "")),
            str(p.get("year", "")),
            str(p.get("abstract", "")),
            str(p.get("zh_summary", "")),
            str(p.get("problem", "")),
            str(p.get("method", "")),
            str(p.get("datasets", "")),
            str(p.get("metrics", "")),
            " ".join(p.get("modules") or []),
            " ".join(p.get("strengths") or []),
            " ".join(p.get("limitations") or []),
            str(p.get("full_text", ""))[:8000],
        ]
        paper_bank[idx] = " ".join(parts).lower()
    for ev in evidences or []:
        c_idx = ev.get("cite")
        if isinstance(c_idx, int) and c_idx in paper_bank:
            paper_bank[c_idx] += " " + str(ev.get("text", "")).lower()

    # Split answer into sentences/bullet lines (never split on decimal points like 40.79!)
    raw_clauses = [
        ln.strip()
        for ln in re.split(r"(?<=[。！？!?\n])\s*|(?<!\d)\.(?!\d)\s+|\n+", text or "")
        if len(ln.strip()) >= 8
    ]
    claim_count = 0
    supported_claims = 0
    numeric_total = 0
    numeric_grounded = 0
    misattributed_numbers: List[str] = []

    for clause in raw_clauses:
        cited_in_clause = [int(m.group(1)) for m in re.finditer(r"\[(\d{1,2})\]", clause)]
        valid_in_clause = [c for c in cited_in_clause if 1 <= c <= paper_count]
        if not valid_in_clause:
            continue
        claim_count += 1
        combined_ref_text = " ".join(paper_bank.get(c, "") for c in set(valid_in_clause))

        # Remove citation brackets & markdown formatting before token overlap check
        clean_clause = re.sub(r"\[\d{1,2}\]", " ", clause)
        clause_toks = [
            t for t in _tokenize_bilingual(clean_clause)
            if len(t) >= 2 and t not in {"文献", "论文", "提出", "方法", "模型", "实验", "结果", "问题", "主要", "通过", "采用"}
        ]
        hits = sum(1 for t in set(clause_toks) if t in combined_ref_text)
        if not clause_toks or hits >= 1:
            supported_claims += 1

        # Numeric grounding check on distinctive decimals / % / dB / GB / B values
        for nm in re.finditer(r"(?<![A-Za-z0-9\.\[])(\d+\.\d+|\d+\s*(?:%|dB|db|GB|GiB|tok/s))(?![0-9\]])", clean_clause):
            val_raw = nm.group(1).strip()
            num_core = re.findall(r"\d+(?:\.\d+)?", val_raw)[0]
            # Ignore trivial small integers or common years
            if "." not in num_core and (int(num_core) <= 10 or 1990 <= int(num_core) <= 2030):
                continue
            numeric_total += 1
            if num_core in combined_ref_text:
                numeric_grounded += 1
            else:
                misattributed_numbers.append(f"{val_raw} (cited {sorted(set(valid_in_clause))})")

    claim_faith = round(supported_claims / claim_count * 100.0, 1) if claim_count > 0 else (100.0 if not nums else 0.0)
    num_rate = round(numeric_grounded / numeric_total * 100.0, 1) if numeric_total > 0 else 100.0
    is_ok = (len(invalid) == 0) and (len(misattributed_numbers) == 0)

    return {
        "cited": nums,
        "valid": valid,
        "invalid": invalid,
        "ok": is_ok,
        "claim_count": claim_count,
        "supported_claims": supported_claims,
        "claim_faithfulness_pct": claim_faith,
        "numeric_total": numeric_total,
        "numeric_grounded": numeric_grounded,
        "numeric_grounding_pct": num_rate,
        "misattributed_numbers": misattributed_numbers[:5],
    }


def _verify_citations(
    text: str,
    paper_count: int,
    papers: Optional[List[Dict[str, Any]]] = None,
    evidences: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    if papers is not None:
        return verify_citation_faithfulness(text, papers, evidences)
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
    *,
    require_live: bool = False,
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
    protocol_used = "offline_planner"
    active_mode = ENGINE_CONFIG.resolve_active_mode()
    if require_live and (active_mode == "demo" or not enabled):
        raise RuntimeError("No live research-agent backend or tools available")

    if active_mode != "demo" and enabled:
        openai_tools = [TOOL_REGISTRY[n].openai_tool_spec() for n in TOOL_REGISTRY if n in enabled]
        paper_brief = "\n".join(
            f"[{i}] {p.get('title_zh') or p.get('title')} ({p.get('year','')}, {p.get('venue','')})"
            for i, p in enumerate(papers, start=1)
        )
        prev_focus = f"\n上轮对话关注的论文编号：{sess['last_paper_indices']}（若用户说“这两篇/刚才那篇/它”，请优先指代这些编号）。" if sess["last_paper_indices"] else ""
        sys_prompt = (
            "你是 SciGraph 科研文献分析智能体（支持原生 Function Calling 多步工具规划）。\n"
            "请严格遵守以下科研诚信与工具调用准则：\n"
            "1) 必须先调用合适的工具检索章节原文、横向对比、挖掘空白或抽取关系，绝不凭记忆空想作答；\n"
            "2) 每一条事实、方法或实验数字后必须紧跟方括号引用编号（如 [1]、[2]），严禁超出当前论文库编号范围；\n"
            "3) 防幻觉与前提纠偏铁律：若用户提问包含张冠李戴的错误前提（如询问 A 论文在 B 论文专属数据集上的指标）或询问当前论文库完全未涉及的领域（如蛋白质折叠 AlphaFold 等），必须先调用检索/总览工具核实，随后明确指出「当前文献未提及该内容 / 该实验实际属于文献 [X] 而非 [Y]」，严禁编造任何数字！\n"
            f"当前论文库共 {len(papers)} 篇：\n{paper_brief or '(空)'}{prev_focus}"
        )
        msgs: List[Dict[str, Any]] = [{"role": "system", "content": sys_prompt}]
        for hist in sess["messages"][-8:]:
            msgs.append({"role": hist["role"], "content": hist["content"][:900]})
        msgs.append({"role": "user", "content": user_msg})

        try:
            for _ in range(max(1, min(max_steps, 4))):
                step_resp = _call_llm_with_tools(msgs, openai_tools=openai_tools, max_tokens=1150, temperature=0.15)
                tag = step_resp["tag"]
                protocol_used = step_resp["protocol"]
                engine_used = f"{tag} · {'Function Calling' if protocol_used == 'native_function_calling' else 'ReAct'} Agent"
                tcalls = step_resp["tool_calls"]

                if not tcalls:
                    final_answer = step_resp["content"]
                    break

                valid_tcalls = [tc for tc in tcalls if tc["name"] in enabled]
                if not valid_tcalls:
                    final_answer = step_resp["content"]
                    break

                msgs.append(step_resp["assistant_message"])
                for tc in valid_tcalls[:3]:
                    tname = tc["name"]
                    targs = tc["arguments"] if isinstance(tc["arguments"], dict) else {}
                    thought = step_resp["thought"] or f"调用 {TOOL_REGISTRY[tname].name_zh} 获取文献依据。"
                    rec = _exec_tool(thought, tname, targs)
                    obs_text = f"[{tname} ({rec['ms']} ms)]\n{rec['_raw'].get('observation', '')[:2600]}"
                    if protocol_used == "native_function_calling":
                        msgs.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc["id"],
                                "name": tname,
                                "content": obs_text,
                            }
                        )
                    else:
                        msgs.append(
                            {
                                "role": "user",
                                "content": f"[Tool Observation]\n{obs_text}\n\n请基于以上工具结果继续下一步，或直接给出带 [1][2] 引用的最终中文回答。",
                            }
                        )
            if not final_answer and steps:
                msgs.append({"role": "user", "content": "请立即汇总以上工具获取的文献证据，直接输出带 [1][2] 引用的中文 Markdown 最终回答（不要再调用工具，若前提不成立请明确纠偏拒答）。"})
                raw_final, tag = _call_llm_messages(msgs, max_tokens=1250, temperature=0.15)
                _, final_answer = _extract_think_and_clean(raw_final)
                engine_used = f"{tag} · Function Calling Agent"
        except Exception:
            if require_live:
                raise
            # Clean fallback to deterministic ReAct planner when upstream API times out
            steps.clear()
            evidences.clear()
            arxiv_candidates.clear()
            artifacts.clear()
            extracted_triple = None
            touched_indices.clear()
            final_answer = ""
            protocol_used = "offline_planner"

    if not final_answer and not require_live:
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

    cite_check = verify_citation_faithfulness(final_answer, papers, dedup_ev)
    public_steps = [{k: v for k, v in s.items() if k != "_raw"} for s in steps]
    turn_index = SESSION_STORE.append_turn(sid, user_msg, final_answer, touched_indices or cite_check["valid"])
    total_ms = round((time.perf_counter() - t_all) * 1000.0, 1)

    return {
        "ok": bool(final_answer),
        "session_id": sid,
        "turn": turn_index,
        "protocol": protocol_used,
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
        openai_tools = [TOOL_REGISTRY[n].openai_tool_spec() for n in TOOL_REGISTRY if n in enabled]
        paper_brief = "\n".join(
            f"[{i}] {p.get('title_zh') or p.get('title')} ({p.get('year','')}, {p.get('venue','')})"
            for i, p in enumerate(papers, start=1)
        )
        prev_focus = f"\n上轮对话关注的论文编号：{sess['last_paper_indices']}（若用户说“这两篇/刚才那篇/它”，请优先指代这些编号）。" if sess["last_paper_indices"] else ""
        sys_prompt = (
            "你是 SciGraph 科研文献分析智能体（支持原生 Function Calling 多步工具规划）。\n"
            "1) 请优先调用工具检索原文、对比文献、挖掘研究空白或抽取概念关系；\n"
            "2) 回答中每条核心结论与指标必须附 [1]、[2] 引用编号，严禁越界或编造；\n"
            "3) 若用户问题包含张冠李戴的错误前提或询问入库文献未涉及的领域，先调工具核实后明确纠偏/拒答。\n"
            f"当前论文库共 {len(papers)} 篇：\n{paper_brief or '(空)'}{prev_focus}"
        )
        msgs: List[Dict[str, Any]] = [{"role": "system", "content": sys_prompt}]
        for hist in sess["messages"][-8:]:
            msgs.append({"role": hist["role"], "content": hist["content"][:900]})
        msgs.append({"role": "user", "content": user_msg})

        need_stream_synthesis = False
        try:
            for _ in range(max(1, min(max_steps, 4))):
                yield {"type": "status", "label": "正在分析问题并规划工具调用…"}
                step_resp = _call_llm_with_tools(msgs, openai_tools=openai_tools, max_tokens=900, temperature=0.15)
                model_tag = step_resp["tag"]
                proto = step_resp["protocol"]
                engine_used = f"{model_tag} · {'Function Calling' if proto == 'native_function_calling' else 'ReAct'} Agent"
                plan_thought = step_resp["thought"]
                if plan_thought:
                    if reasoning_parts:
                        reasoning_parts.append("\n")
                        yield {"type": "thought", "delta": "\n"}
                    reasoning_parts.append(plan_thought)
                    yield {"type": "thought", "delta": plan_thought}

                tcalls = [tc for tc in step_resp["tool_calls"] if tc["name"] in enabled]
                if not tcalls:
                    if step_resp["content"]:
                        final_parts.append(step_resp["content"])
                        streamed_any_delta = True
                        yield {"type": "delta", "delta": step_resp["content"]}
                        need_stream_synthesis = False
                    else:
                        need_stream_synthesis = bool(steps)
                    break

                msgs.append(step_resp["assistant_message"])
                for tc in tcalls[:3]:
                    action = tc["name"]
                    action_input = tc["arguments"] if isinstance(tc["arguments"], dict) else {}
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
                    obs_text = f"[{action} ({rec['ms']} ms)]\n{rec['_raw'].get('observation', '')[:2600]}"
                    if proto == "native_function_calling":
                        msgs.append({"role": "tool", "tool_call_id": tc["id"], "name": action, "content": obs_text})
                    else:
                        msgs.append({"role": "user", "content": f"[Tool Observation]\n{obs_text}"})
                need_stream_synthesis = True

            if need_stream_synthesis and not final_parts:
                yield {"type": "status", "label": "正在结合文献依据实时流式生成回答…"}
                synth_msgs = list(msgs)
                synth_msgs.append({
                    "role": "user",
                    "content": "现在请直接汇总以上工具结果，流式输出严格忠于文献依据的中文 Markdown 最终回答（带 [1][2] 引用编号；若用户前提有误请明确纠偏）。",
                })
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

    cite_check = verify_citation_faithfulness(final_answer, papers, dedup_ev)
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
