/* ==========================================================================
   SciGraph v3.0 Frontend Application (Zero External Dependencies)
   Paper Library · PDF/arXiv Import · Comparison Matrix · RAG Q&A ·
   Related Work & BibTeX · Gap & Idea Miner · Interactive SVG KG & Benchmarks
   ========================================================================== */

(() => {
  "use strict";

  const state = {
    bench: null,
    status: null,
    relMap: {},
    packs: [],
    papers: [],
    activePackId: "llm_agent",
    homeCategory: "ALL",
    homeMentionIds: [],
    homeMentionRange: null,
    homeMentionItems: [],
    homeMentionActiveIdx: 0,
    activePaperId: null,
    activeView: "home",
    leftOpen: window.innerWidth >= 1180,
    rightOpen: false,
    rightUserOverride: null,
    chatScope: "selected", // "current" | "selected"
    studioMode: "ideas", // "ideas" | "review"
    graphMode: "library", // "library" | "scierc" | "single"
    sciercInited: false,
    singleInited: false,
    ideasData: null,
    ideasKey: "",
    reviewData: null,
    reviewKey: "",
    kgPayload: null,
    activeRelFilter: "ALL",
    selectedTripleId: null,
    selectedNode: null,
    hoveredNode: null,
    selectedPathEdgeIds: null,
    graphLayout: "cluster",
    graphLang: "bi", // "zh" | "bi" | "en"
    graphScope: "all", // "all" | "focus"
    kgDrawerOpen: false,
    kgNodes: [],
    kgEdges: [],
    kgClusters: [],
    kgSize: { w: 960, h: 600 },
    kgTransform: { x: 0, y: 0, scale: 1 },
    activeRole: "overview",
    accMetrics: new Set(["macro_f1", "strict_e2e", "entity_exact"]),
    servingMetric: "throughput",
    extractMode: "visual",
    lastExtractJson: "{}",
    nextSuggestTarget: "head",
    pendingFile: null,
    // v3.5 / v4.0 additions
    paperDetailMode: "card", // "card" | "sections" | "abstract" | "bibtex"
    sectionCat: "all",
    sectionQuery: "",
    qaMode: "matrix", // "matrix" | "rag"
    agentTools: [],
    enabledTools: new Set(),
    chatSessionId: "",
    chatMessages: [],
    chatTurnCount: 0,
    chatActiveEvidences: [],
    chatAbort: null,
    chatStreamTimer: null,
    chatArxivMap: {},
    chatArtifactMap: {},
    exportDoc: null, // { kind, deckType, title, filename, markdown, meta }
    exportViewMode: "preview", // "preview" | "raw"
  };

  const SVG_NS = "http://www.w3.org/2000/svg";
  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  function esc(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function svgEl(tag, attrs = {}, text = null) {
    const el = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (v !== null && v !== undefined) el.setAttribute(k, String(v));
    }
    if (text !== null) el.textContent = text;
    return el;
  }

  let toastTimer = null;
  function showToast(msg) {
    const el = $("#toast");
    el.textContent = msg;
    el.classList.remove("hidden");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.add("hidden"), 2600);
  }

  function downloadBlob(content, filename, mime) {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  async function copyText(text, label = "已复制到剪贴板") {
    try {
      await navigator.clipboard.writeText(text);
      showToast(label);
    } catch (_) {
      showToast("复制失败，请手动选中复制");
    }
  }

  function relMeta(code) {
    return (
      state.relMap[code] || {
        code,
        zh: code,
        zh_full: code,
        color: "#475569",
        bg: "#f1f5f9",
        border: "#cbd5e1",
      }
    );
  }

  function relBadgeHtml(code, mode = "zh") {
    const m = relMeta(code);
    let label = m.zh;
    if (mode === "both") label = `${m.zh} · ${code}`;
    else if (mode === "en") label = code;
    return `<span class="rel-badge" title="${esc(m.zh_full || m.zh)} (${esc(code)})" style="color:${m.color};background:${m.bg};border-color:${m.border}"><span class="rel-dot"></span>${esc(label)}</span>`;
  }

  // Safe lightweight Markdown -> HTML renderer (headings, lists, pipe tables, code fences, hr, clickable [1][2])
  function renderSimpleMarkdown(md, clickableCites = true) {
    const lines = String(md || "").split(/\r?\n/);
    const out = [];
    let listTag = null;
    let inCode = false;
    let codeBuf = [];
    let i = 0;

    const inlineFmt = (raw) => {
      let s = esc(raw);
      s = s.replace(/`([^`]+)`/g, "<code>$1</code>");
      s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
      s = s.replace(/\*([^*]+)\*/g, "<em>$1</em>");
      if (clickableCites) {
        s = s.replace(/\[(\d+)\]/g, `<button class="cite-chip" data-cite="$1" type="button">[$1]</button>`);
      }
      return s;
    };

    const closeList = () => {
      if (listTag) {
        out.push(`</${listTag}>`);
        listTag = null;
      }
    };

    const parsePipeRow = (row) =>
      row
        .replace(/^\|/, "")
        .replace(/\|$/, "")
        .split("|")
        .map((c) => c.trim());

    while (i < lines.length) {
      const line = lines[i];
      const t = line.trim();

      if (t.startsWith("```")) {
        closeList();
        if (inCode) {
          out.push(`<pre class="code-box mono md-pre">${esc(codeBuf.join("\n"))}</pre>`);
          codeBuf = [];
          inCode = false;
        } else {
          inCode = true;
          codeBuf = [];
        }
        i += 1;
        continue;
      }
      if (inCode) {
        codeBuf.push(line);
        i += 1;
        continue;
      }
      if (!t || (t.startsWith("<!--") && t.endsWith("-->"))) {
        closeList();
        i += 1;
        continue;
      }
      if (t === "---" || t === "***") {
        closeList();
        out.push("<hr/>");
        i += 1;
        continue;
      }
      // Pipe table detection
      if (t.startsWith("|") && i + 1 < lines.length && /^\|?[\s:\-|]+\|[\s:\-|]*$/.test(lines[i + 1].trim())) {
        closeList();
        const headers = parsePipeRow(t);
        i += 2;
        const bodyRows = [];
        while (i < lines.length && lines[i].trim().startsWith("|")) {
          bodyRows.push(parsePipeRow(lines[i].trim()));
          i += 1;
        }
        const ths = headers.map((h) => `<th>${inlineFmt(h)}</th>`).join("");
        const trs = bodyRows.map((r) => `<tr>${r.map((c) => `<td>${inlineFmt(c)}</td>`).join("")}</tr>`).join("");
        out.push(`<div class="table-scroll"><table class="acad-table md-table"><thead><tr>${ths}</tr></thead><tbody>${trs}</tbody></table></div>`);
        continue;
      }
      if (t.startsWith("### ")) {
        closeList();
        out.push(`<h3>${inlineFmt(t.slice(4))}</h3>`);
      } else if (t.startsWith("## ")) {
        closeList();
        out.push(`<h2>${inlineFmt(t.slice(3))}</h2>`);
      } else if (t.startsWith("# ")) {
        closeList();
        out.push(`<h2 style="font-size:17px;">${inlineFmt(t.slice(2))}</h2>`);
      } else if (t.startsWith("> ")) {
        closeList();
        out.push(`<blockquote>${inlineFmt(t.slice(2))}</blockquote>`);
      } else if (/^[-•*]\s+/.test(t)) {
        if (listTag !== "ul") {
          closeList();
          out.push("<ul>");
          listTag = "ul";
        }
        out.push(`<li>${inlineFmt(t.replace(/^[-•*]\s+/, ""))}</li>`);
      } else if (/^\d+\.\s+/.test(t)) {
        if (listTag !== "ol") {
          closeList();
          out.push("<ol>");
          listTag = "ol";
        }
        out.push(`<li>${inlineFmt(t.replace(/^\d+\.\s+/, ""))}</li>`);
      } else {
        closeList();
        out.push(`<p>${inlineFmt(t)}</p>`);
      }
      i += 1;
    }
    if (inCode && codeBuf.length) {
      out.push(`<pre class="code-box mono md-pre">${esc(codeBuf.join("\n"))}</pre>`);
    }
    closeList();
    return out.join("");
  }

  function highlightSentenceHtml(clean, headSpan, tailSpan) {
    const text = String(clean || "");
    const spans = [];
    if (Array.isArray(headSpan) && headSpan.length === 2 && headSpan[0] >= 0 && headSpan[1] <= text.length && headSpan[0] < headSpan[1]) {
      spans.push({ start: headSpan[0], end: headSpan[1], cls: "hl-head", role: "起点词 (Head)" });
    }
    if (Array.isArray(tailSpan) && tailSpan.length === 2 && tailSpan[0] >= 0 && tailSpan[1] <= text.length && tailSpan[0] < tailSpan[1]) {
      spans.push({ start: tailSpan[0], end: tailSpan[1], cls: "hl-tail", role: "终点词 (Tail)" });
    }
    spans.sort((a, b) => a.start - b.start);
    if (!spans.length || (spans.length === 2 && spans[0].end > spans[1].start)) return esc(text);
    let out = "", cur = 0;
    for (const sp of spans) {
      out += esc(text.slice(cur, sp.start));
      out += `<span class="${sp.cls}" title="${sp.role}">${esc(text.slice(sp.start, sp.end))}</span>`;
      cur = sp.end;
    }
    return out + esc(text.slice(cur));
  }

  function highlightMarkedTextHtml(marked) {
    const raw = String(marked || "");
    const re = /\[\[\s*(.*?)\s*\]\]|<<\s*(.*?)\s*>>/g;
    let out = "", cur = 0, m;
    while ((m = re.exec(raw)) !== null) {
      out += esc(raw.slice(cur, m.index));
      if (m[1] !== undefined) out += `<span class="hl-head">${esc(m[1])}</span>`;
      else out += `<span class="hl-tail">${esc(m[2])}</span>`;
      cur = re.lastIndex;
    }
    return out + esc(raw.slice(cur));
  }

  // -------------------- Tooltip --------------------
  const tooltipEl = $("#chart-tooltip");
  function showTooltip(evt, html) {
    tooltipEl.innerHTML = html;
    tooltipEl.classList.remove("hidden");
    moveTooltip(evt);
  }
  function moveTooltip(evt) {
    const pad = 14;
    let x = evt.clientX + pad, y = evt.clientY + pad;
    const rect = tooltipEl.getBoundingClientRect();
    if (x + rect.width > window.innerWidth - 10) x = evt.clientX - rect.width - pad;
    if (y + rect.height > window.innerHeight - 10) y = evt.clientY - rect.height - pad;
    tooltipEl.style.left = `${Math.max(8, x)}px`;
    tooltipEl.style.top = `${Math.max(8, y)}px`;
  }
  function hideTooltip() {
    tooltipEl.classList.add("hidden");
  }
  function bindDynamicTips(container) {
    container.querySelectorAll("[data-tip]").forEach((el) => {
      el.addEventListener("mouseenter", (evt) => showTooltip(evt, esc(el.dataset.tip)));
      el.addEventListener("mousemove", moveTooltip);
      el.addEventListener("mouseleave", hideTooltip);
    });
  }

  function getSelectedPapers() {
    const sel = state.papers.filter((p) => p.selected !== false);
    return sel.length ? sel : state.papers;
  }

  function getActivePaper() {
    return state.papers.find((p) => p.id === state.activePaperId) || state.papers[0] || null;
  }

  function getPaperShortName(p) {
    if (!p) return "";
    const en = String(p.title || "").trim();
    const zh = String(p.title_zh || "").trim();

    // 1. Explicit English colon prefix (e.g. "LoRA: ...", "MWC-Net: ...", "iTransformer: ...")
    const colon = en.match(/^([A-Za-z][A-Za-z0-9._+-]{1,18})\s*:/);
    if (colon) return colon[1];

    // 2. Trailing recognizable tool/model acronym (e.g. "...推理引擎 vLLM")
    const trail = zh.match(/(?:^|\s)([A-Za-z][A-Za-z0-9._+-]{1,14})$/);
    if (trail && /[A-Z]/.test(trail[1])) return trail[1];

    // 3. Parenthetical English/model identifier in title or title_zh (ignoring author badges)
    const parens = [...en.matchAll(/\(([^()]{2,26})\)/g), ...zh.matchAll(/[（(]([^（）()]{2,26})[）)]/g)];
    for (const m of parens) {
      const part = m[1].split(/[·|｜/]/)[0].replace(/\s+Paradigm$/i, "").trim();
      if (/^[A-Za-z0-9][A-Za-z0-9._+\-\s]{1,18}$/.test(part) && /[A-Za-z]/.test(part) && part.split(/\s+/).length <= 2) {
        return part;
      }
    }

    // 4. Known compound technical tokens in Chinese title (e.g. "TVF-EMD", "JPEG2000")
    const tok = zh.match(/\b(TVF-EMD|JPEG2000|CCSDS|CTCSN|PagedAttention|PaperQA2|PatchTST|iTransformer|xLSTM|SciERC|QLoRA|LoRA)\b/);
    if (tok) return tok[1];

    return "";
  }

  function getPaperDisplayLabel(p, maxLen = 14) {
    if (!p) return "当前篇";
    const s = getPaperShortName(p);
    if (s) return s;
    const base = String(p.title_zh || p.title || "当前篇").trim();
    return base.length > maxLen ? `${base.slice(0, maxLen)}…` : base;
  }

  function getAgentScopePapers() {
    if (state.chatScope === "current") {
      const cur = getActivePaper();
      return cur ? [cur] : [];
    }
    return getSelectedPapers();
  }

  function renderAgentScope() {
    const curBtn = $("#scope-btn-current");
    const selBtn = $("#scope-btn-selected");
    const inp = $("#chat-input");
    const cur = getActivePaper();
    const selCount = getSelectedPapers().length;
    if (!cur && state.chatScope === "current") state.chatScope = "selected";

    if (curBtn) {
      curBtn.classList.toggle("hidden", !cur);
      const label = getPaperDisplayLabel(cur, 12);
      curBtn.textContent = cur ? `当前 · ${label}` : "当前篇";
      curBtn.title = cur ? `仅围绕《${cur.title_zh || cur.title}》提问` : "";
      const active = state.chatScope === "current";
      curBtn.classList.toggle("active", active);
      curBtn.setAttribute("aria-checked", String(active));
    }
    if (selBtn) {
      selBtn.textContent = `已选 ${selCount} 篇`;
      selBtn.title = `围绕左侧已勾选的 ${selCount} 篇文献提问`;
      const active = state.chatScope === "selected";
      selBtn.classList.toggle("active", active);
      selBtn.setAttribute("aria-checked", String(active));
    }
    if (inp) {
      if (state.chatScope === "current" && cur) {
        inp.placeholder = `围绕「${getPaperDisplayLabel(cur, 16)}」提问，Enter 发送`;
      } else if (selCount > 0) {
        inp.placeholder = `围绕已选 ${selCount} 篇文献提问，Enter 发送`;
      } else {
        inp.placeholder = "输入问题，Enter 发送（Shift+Enter 换行）";
      }
    }
  }

  function updateHomePlaceholder() {
    const ta = $("#home-prompt-input");
    if (!ta) return;
    if (state.papers.length >= 2) {
      const a = getPaperDisplayLabel(state.papers[0], 14);
      const b = getPaperDisplayLabel(state.papers[1], 14);
      ta.placeholder = `例如：对比 ${a} 和 ${b} 的方法与局限，或输入你想检索的方向`;
    } else if (state.papers.length === 1) {
      const a = getPaperDisplayLabel(state.papers[0], 16);
      ta.placeholder = `例如：总结 ${a} 的核心方法与局限，或输入你想检索的方向`;
    } else {
      ta.placeholder = "输入科研问题，或先上传 PDF / 搜 arXiv 导入论文";
    }
  }

  function selectionKey() {
    return getSelectedPapers().map((p) => p.id).join("|");
  }

  // -------------------- Navigation & 3-Pane Shell --------------------
  let homeMotionController = null;

  function isFullCanvasView(viewName) {
    return viewName === "home" || viewName === "guide" || viewName === "tech";
  }

  let lastNonTechView = "home";

  const VIEW_LABELS = {
    home: "首页",
    library: "论文速读",
    compare: "论文对比",
    studio: "创新点挖掘",
    graph: "关系图谱",
    tech: "技术实测",
    guide: "使用指南",
  };

  function setMobileNavOpen(open) {
    const pop = $("#mobile-nav-pop");
    const btn = $("#btn-mobile-nav");
    if (!pop || !btn) return;
    pop.classList.toggle("hidden", !open);
    btn.setAttribute("aria-expanded", open ? "true" : "false");
  }

  const compactViewportMQ = typeof window.matchMedia === "function" ? window.matchMedia("(max-width: 1180px)") : null;

  function isCompactViewport() {
    return compactViewportMQ ? compactViewportMQ.matches : document.documentElement.clientWidth <= 1180;
  }

  function updateShellLayout() {
    const shell = $("#app-shell");
    if (!shell) return;
    const isFull = isFullCanvasView(state.activeView);
    const isCompact = isCompactViewport();
    // Never allow both overlay drawers to stay open simultaneously when viewport is <= 1180px
    if (isCompact && state.leftOpen && state.rightOpen) {
      state.leftOpen = false;
    }
    shell.classList.toggle("is-home", isFull);
    shell.classList.toggle("left-collapsed", isFull || !state.leftOpen);
    shell.classList.toggle("right-collapsed", isFull || !state.rightOpen);

    const btnL = $("#btn-toggle-left");
    const btnR = $("#btn-toggle-right");
    if (btnL) {
      btnL.classList.toggle("hidden", isFull);
      btnL.classList.toggle("active", !isFull && state.leftOpen);
      btnL.setAttribute("aria-expanded", String(!isFull && state.leftOpen));
    }
    if (btnR) {
      btnR.classList.toggle("hidden", isFull);
      btnR.classList.toggle("active", !isFull && state.rightOpen);
      btnR.setAttribute("aria-expanded", String(!isFull && state.rightOpen));
    }
    const bd = $("#drawer-backdrop");
    if (bd) {
      bd.classList.toggle("hidden", isFull || !isCompact || (!state.leftOpen && !state.rightOpen));
    }
  }

  const VALID_VIEWS = ["home", "library", "compare", "studio", "graph", "tech", "guide"];
  let userNavigated = false;
  let wsAnimTimer = null;

  function parseHashView() {
    const raw = (window.location.hash || "").replace(/^#\/?/, "").split("?")[0].trim().toLowerCase();
    return VALID_VIEWS.includes(raw) ? raw : "home";
  }

  function keepActiveNavTabVisible(viewName) {
    const nav = $(".topbar .nav-tabs");
    if (!nav || nav.scrollWidth <= nav.clientWidth + 1) return;
    if (viewName === "home") {
      nav.scrollLeft = 0;
      return;
    }
    const active = nav.querySelector(`.nav-tab[data-view="${viewName}"]`);
    if (!active) return;
    const left = active.offsetLeft;
    const right = left + active.offsetWidth;
    if (left < nav.scrollLeft) {
      nav.scrollLeft = Math.max(0, left - 8);
    } else if (right > nav.scrollLeft + nav.clientWidth) {
      nav.scrollLeft = right - nav.clientWidth + 8;
    }
  }

  function switchView(viewName, updateHash = true) {
    if (!VALID_VIEWS.includes(viewName)) viewName = "home";
    if (updateHash === true) userNavigated = true;
    const prevView = state.activeView;
    const isTech = viewName === "tech";
    if (!isTech) lastNonTechView = viewName;
    const isFull = isFullCanvasView(viewName);
    const enteringWs = isFullCanvasView(prevView) && !isFull;
    state.activeView = viewName;
    document.body.classList.toggle("standalone-tech", isTech);
    const techBackBtn = $("#btn-tech-back");
    const techBackLbl = $("#tech-back-label");
    const pageTitleEl = $("#topbar-page-title");
    if (techBackBtn) techBackBtn.classList.toggle("hidden", !isTech);
    if (techBackLbl) techBackLbl.textContent = `返回${VIEW_LABELS[lastNonTechView] || "首页"}`;
    if (pageTitleEl) pageTitleEl.classList.toggle("hidden", !isTech);
    $$(".nav-tab").forEach((btn) => {
      const active = btn.dataset.view === viewName;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
    });
    $$("#mobile-nav-pop .mnav-item").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.view === viewName);
    });
    const mLbl = $("#mobile-view-label");
    if (mLbl) mLbl.textContent = VIEW_LABELS[viewName] || "导航";
    setMobileNavOpen(false);
    hideCitePreview();
    hideTooltip();
    state.hoveredNode = null;
    closeHomeMentionPop();
    closeStudioExportMenu();
    $$(".view").forEach((sec) => {
      const isTarget = sec.id === `view-${viewName}`;
      sec.classList.toggle("active", isTarget);
    });
    const shell = $("#app-shell");
    if (shell) {
      clearTimeout(wsAnimTimer);
      if (enteringWs && !isCompactViewport()) {
        shell.classList.remove("entering-ws");
        void shell.offsetWidth;
        shell.classList.add("entering-ws");
        wsAnimTimer = setTimeout(() => shell.classList.remove("entering-ws"), 400);
      } else {
        shell.classList.remove("entering-ws");
      }
    }
    const targetHash = `#${viewName}`;
    if (updateHash === "replace") {
      if (window.location.hash !== targetHash) {
        history.replaceState({ view: viewName }, "", targetHash);
      }
    } else if (updateHash && window.location.hash !== targetHash) {
      history.pushState({ view: viewName }, "", targetHash);
    }

    // Auto-manage right rail on wide analytical tabs below 1480px unless explicitly toggled by the user on a wide tab
    const compact = isCompactViewport();
    if (!isFull && !compact) {
      const isWideTab = ["compare", "studio", "graph", "tech"].includes(viewName);
      if (isWideTab && window.innerWidth < 1480) {
        state.rightOpen = false;
      } else if (state.rightUserOverride !== null) {
        state.rightOpen = state.rightUserOverride;
      } else {
        state.rightOpen = false;
      }
      state.leftOpen = true;
    } else if (compact) {
      state.leftOpen = false;
      state.rightOpen = false;
    }
    updateShellLayout();
    keepActiveNavTabVisible(viewName);

    const stage = $("#center-stage");
    if (stage) stage.scrollTop = 0;
    if (window.scrollY > 0) window.scrollTo(0, 0);

    if (viewName === "home") renderHomePapers();
    if (viewName === "compare") renderCompareMatrix();
    if (viewName === "studio") onEnterStudio();
    if (viewName === "graph") onEnterGraph();
    if (viewName === "tech" && state.bench) renderAllBenchCharts();
    homeMotionController?.sync();
  }

  // -------------------- Home Hero Constellation & Rotating Keyword --------------------
  function initHomeMotion() {
    const view = $("#view-home");
    const canvas = $("#home-canvas");
    const rotator = $("#hero-rotator");
    if (!view) return null;

    const reduceQuery = window.matchMedia ? window.matchMedia("(prefers-reduced-motion: reduce)") : { matches: false };
    let reduced = Boolean(reduceQuery.matches);

    // 1. Rotating keyword slot
    const words = rotator ? Array.from(rotator.querySelectorAll(".hr-word")) : [];
    let wordIdx = 0;
    let rotTimer = null;
    let rotHover = false;

    const measureRotator = () => {
      if (!rotator || !words.length) return;
      const w = Math.ceil(words[wordIdx].offsetWidth) + 4;
      if (w > 4) rotator.style.width = `${w}px`;
    };

    const resetRotatorWords = () => {
      words.forEach((el, idx) => {
        el.classList.add("no-trans");
        el.classList.toggle("is-active", idx === wordIdx);
        el.classList.remove("is-leaving");
      });
      requestAnimationFrame(() => words.forEach((el) => el.classList.remove("no-trans")));
      measureRotator();
    };

    const stepWord = () => {
      if (words.length < 2 || rotHover || reduced || state.activeView !== "home" || document.hidden) return;
      const prev = words[wordIdx];
      wordIdx = (wordIdx + 1) % words.length;
      const next = words[wordIdx];

      next.classList.add("no-trans");
      next.classList.remove("is-leaving", "is-active");
      void next.offsetWidth;
      next.classList.remove("no-trans");

      prev.classList.remove("is-active");
      prev.classList.add("is-leaving");
      next.classList.add("is-active");
      measureRotator();

      setTimeout(() => {
        if (!prev.classList.contains("is-active")) {
          prev.classList.add("no-trans");
          prev.classList.remove("is-leaving");
          void prev.offsetWidth;
          prev.classList.remove("no-trans");
        }
      }, 560);
    };

    const titleEl = view.querySelector(".home-title");
    if (titleEl) {
      titleEl.addEventListener("mouseenter", () => { rotHover = true; });
      titleEl.addEventListener("mouseleave", () => { rotHover = false; });
    }
    if (document.fonts && document.fonts.ready) {
      document.fonts.ready.then(measureRotator).catch(() => {});
    }
    measureRotator();

    // 2. Knowledge-graph constellation canvas
    const ctx = canvas ? canvas.getContext("2d") : null;
    let width = 0;
    let height = 0;
    let nodes = [];
    let rafId = 0;
    let resizeRafId = 0;
    let lastTs = 0;
    const pointer = { x: -9999, y: -9999, active: false };
    const palettes = [
      { rgb: "100, 116, 139", alpha: 0.44, weight: 0.62, accent: false },
      { rgb: "30, 67, 136", alpha: 0.56, weight: 0.24, accent: true },
      { rgb: "4, 120, 87", alpha: 0.52, weight: 0.14, accent: true },
    ];

    // Lightweight seeded generator so the initial composition stays evenly framed
    let seed = 20260409;
    const rand = () => {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      return seed / 4294967296;
    };

    const buildNodes = (w, h) => {
      const target = Math.max(24, Math.min(54, Math.round((w * h) / 21500)));
      const cols = Math.max(4, Math.round(Math.sqrt((target * w) / Math.max(h, 240))));
      const rows = Math.max(3, Math.ceil(target / cols));
      const cellW = w / cols;
      const cellH = h / rows;
      seed = 20260409;
      nodes = [];
      for (let r = 0; r < rows && nodes.length < target; r++) {
        for (let c = 0; c < cols && nodes.length < target; c++) {
          const pick = rand();
          const pal = pick < palettes[0].weight ? palettes[0] : pick < palettes[0].weight + palettes[1].weight ? palettes[1] : palettes[2];
          const isHub = rand() < 0.18;
          const angle = rand() * Math.PI * 2;
          const speed = 0.14 + rand() * 0.22;
          nodes.push({
            x: (c + 0.18 + rand() * 0.64) * cellW,
            y: (r + 0.18 + rand() * 0.64) * cellH,
            vx: Math.cos(angle) * speed,
            vy: Math.sin(angle) * speed,
            r: isHub ? 3.5 + rand() * 1.1 : 1.6 + rand() * 1.15,
            hub: isHub,
            pal,
          });
        }
      }
    };

    const resizeCanvas = () => {
      if (!canvas || !ctx) return;
      const nextW = view.clientWidth;
      const nextH = view.clientHeight;
      if (nextW < 10 || nextH < 10) return;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const sizeChanged = Math.abs(nextW - width) > 4 || Math.abs(nextH - height) > 4;
      width = nextW;
      height = nextH;
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      if (!nodes.length || sizeChanged) buildNodes(width, height);
      measureRotator();
      if (reduced || !rafId) drawFrame(0);
    };

    const drawFrame = (dtScale) => {
      if (!ctx || !width || !height) return;
      const linkDist = width < 700 ? 126 : 178;
      const linkDistSq = linkDist * linkDist;
      const ptrDist = 185;
      const ptrDistSq = ptrDist * ptrDist;
      const pad = 28;

      if (dtScale > 0) {
        for (let i = 0; i < nodes.length; i++) {
          const n = nodes[i];
          if (pointer.active) {
            const dx = pointer.x - n.x;
            const dy = pointer.y - n.y;
            const dSq = dx * dx + dy * dy;
            if (dSq > 160 && dSq < ptrDistSq) {
              const pull = (1 - Math.sqrt(dSq) / ptrDist) * 0.012 * dtScale;
              n.vx += (dx / Math.sqrt(dSq)) * pull;
              n.vy += (dy / Math.sqrt(dSq)) * pull;
            }
          }
          // Soft speed clamp so cursor hover never scatters nodes aggressively
          const spd = Math.hypot(n.vx, n.vy);
          if (spd > 0.52) {
            n.vx *= 0.96;
            n.vy *= 0.96;
          }
          n.x += n.vx * dtScale;
          n.y += n.vy * dtScale;
          if (n.x < -pad) n.x = width + pad;
          else if (n.x > width + pad) n.x = -pad;
          if (n.y < -pad) n.y = height + pad;
          else if (n.y > height + pad) n.y = -pad;
        }
      }

      ctx.clearRect(0, 0, width, height);
      ctx.lineWidth = 1;

      // Connecting graph edges
      for (let i = 0; i < nodes.length; i++) {
        const a = nodes[i];
        for (let j = i + 1; j < nodes.length; j++) {
          const b = nodes[j];
          const dx = a.x - b.x;
          const dy = a.y - b.y;
          const dSq = dx * dx + dy * dy;
          if (dSq >= linkDistSq) continue;
          const fade = 1 - Math.sqrt(dSq) / linkDist;
          const accented = a.pal.accent || b.pal.accent;
          const tintRgb = a.pal.accent ? a.pal.rgb : b.pal.rgb;
          const baseAlpha = accented ? 0.28 : 0.23;
          ctx.strokeStyle = accented
            ? `rgba(${tintRgb}, ${(fade * baseAlpha).toFixed(3)})`
            : `rgba(100, 116, 139, ${(fade * baseAlpha).toFixed(3)})`;
          ctx.beginPath();
          ctx.moveTo(a.x, a.y);
          ctx.lineTo(b.x, b.y);
          ctx.stroke();
        }
        if (pointer.active) {
          const dx = pointer.x - a.x;
          const dy = pointer.y - a.y;
          const dSq = dx * dx + dy * dy;
          if (dSq < ptrDistSq) {
            const fade = 1 - Math.sqrt(dSq) / ptrDist;
            ctx.strokeStyle = `rgba(30, 67, 136, ${(fade * 0.36).toFixed(3)})`;
            ctx.beginPath();
            ctx.moveTo(a.x, a.y);
            ctx.lineTo(pointer.x, pointer.y);
            ctx.stroke();
          }
        }
      }

      // Nodes (solid minor entities + hollow hub nodes echoing the SciGraph emblem)
      for (let i = 0; i < nodes.length; i++) {
        const n = nodes[i];
        ctx.beginPath();
        ctx.arc(n.x, n.y, n.r, 0, Math.PI * 2);
        if (n.hub) {
          ctx.fillStyle = "rgba(255, 255, 255, 0.92)";
          ctx.fill();
          ctx.lineWidth = 1.45;
          ctx.strokeStyle = `rgba(${n.pal.rgb}, ${(n.pal.alpha + 0.14).toFixed(3)})`;
          ctx.stroke();
          ctx.lineWidth = 1;
        } else {
          ctx.fillStyle = `rgba(${n.pal.rgb}, ${n.pal.alpha})`;
          ctx.fill();
        }
      }
    };

    const tick = (ts) => {
      if (state.activeView !== "home" || document.hidden || reduced) {
        rafId = 0;
        return;
      }
      const dt = lastTs ? Math.min(40, ts - lastTs) : 16.67;
      lastTs = ts;
      drawFrame(dt / 16.67);
      rafId = requestAnimationFrame(tick);
    };

    const stop = () => {
      if (resizeRafId) {
        cancelAnimationFrame(resizeRafId);
        resizeRafId = 0;
      }
      if (rafId) {
        cancelAnimationFrame(rafId);
        rafId = 0;
      }
      if (rotTimer) {
        clearInterval(rotTimer);
        rotTimer = null;
      }
      lastTs = 0;
    };

    const sync = () => {
      const shouldRun = state.activeView === "home" && !document.hidden;
      if (!shouldRun) {
        stop();
        return;
      }
      if (!resizeRafId) {
        resizeRafId = requestAnimationFrame(() => {
          resizeRafId = 0;
          if (state.activeView !== "home" || document.hidden) return;
          resizeCanvas();
          if (reduced) {
            wordIdx = 0;
            resetRotatorWords();
            drawFrame(0);
          }
        });
      }
      if (reduced) {
        if (rafId) {
          cancelAnimationFrame(rafId);
          rafId = 0;
        }
        if (rotTimer) {
          clearInterval(rotTimer);
          rotTimer = null;
        }
        return;
      }
      if (canvas && ctx && !rafId) {
        lastTs = 0;
        rafId = requestAnimationFrame(tick);
      }
      if (words.length > 1 && !rotTimer) {
        rotTimer = setInterval(stepWord, 2800);
      }
    };

    view.addEventListener("mousemove", (e) => {
      const rect = view.getBoundingClientRect();
      pointer.x = e.clientX - rect.left;
      pointer.y = e.clientY - rect.top;
      pointer.active = true;
    });
    view.addEventListener("mouseleave", () => {
      pointer.active = false;
    });
    if (typeof ResizeObserver !== "undefined") {
      new ResizeObserver(() => {
        if (state.activeView === "home") resizeCanvas();
      }).observe(view);
    }
    window.addEventListener("resize", () => {
      if (state.activeView === "home") resizeCanvas();
    });
    document.addEventListener("visibilitychange", sync);
    if (reduceQuery.addEventListener) {
      reduceQuery.addEventListener("change", (e) => {
        reduced = e.matches;
        sync();
      });
    }

    return { sync };
  }

  // -------------------- Status & Engine Config Modal --------------------
  const ENGINE_PRESETS = {
    vllm: { mode: "vllm", url: "http://127.0.0.1:8000/v1/chat/completions", model: "scigraph-qwen2.5-7b-grpo", key: "" },
    ollama_7b: { mode: "vllm", url: "http://127.0.0.1:11434/v1/chat/completions", model: "scigraph-7b-grpo", key: "" },
    vllm_autodl: { mode: "vllm", url: "http://127.0.0.1:8000/v1/chat/completions", model: "/root/autodl-tmp/scigraph-gguf/SciGraph-Qwen2.5-7B-GRPO-HF", key: "" },
    qwen: { mode: "api", url: "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions", model: "qwen-plus", key: "" },
    ark_deepseek: { mode: "api", url: "https://ark.cn-beijing.volces.com/api/v3/chat/completions", model: "deepseek-v4-flash-ga-260731", key: "" },
    modelscope: { mode: "api", url: "https://api-inference.modelscope.cn/v1/chat/completions", model: "Qwen/Qwen2.5-72B-Instruct", key: "" },
    deepseek: { mode: "api", url: "https://api.deepseek.com/v1/chat/completions", model: "deepseek-chat", key: "" },
  };

  const MODE_LABELS = { demo: "离线", api: "在线", vllm: "本地" };
  const modeDrafts = {
    api: { url: ENGINE_PRESETS.qwen.url, model: ENGINE_PRESETS.qwen.model, key: "" },
    vllm: { url: ENGINE_PRESETS.vllm.url, model: ENGINE_PRESETS.vllm.model, key: "" },
  };
  let modalSelectedMode = "demo";

  function normalizeUiMode(configured, active) {
    if (configured === "demo" || configured === "api" || configured === "vllm") return configured;
    if (active === "api" || active === "vllm") return active;
    return "demo";
  }

  function isLocalEndpointUrl(u) {
    return /^https?:\/\/(127\.0\.0\.1|localhost|0\.0\.0\.0|192\.168\.\d+\.\d+|10\.\d+\.\d+\.\d+|172\.(1[6-9]|2\d|3[01])\.\d+\.\d+|[a-z0-9\-]+\.local)(:\d+)?(\/|$)/i.test(String(u || "").trim());
  }

  function syncOnlinePresetHighlight() {
    const curUrl = ($("#cfg-url")?.value || "").trim();
    const curModel = ($("#cfg-model")?.value || "").trim();
    $$("#cfg-online-presets .preset-opt").forEach((b) => {
      const p = ENGINE_PRESETS[b.dataset.preset];
      const matched = Boolean(p && modalSelectedMode === "api" && curUrl === p.url && curModel === p.model);
      b.classList.toggle("active", matched);
    });
    $$("#cfg-local-presets .preset-opt").forEach((b) => {
      const p = ENGINE_PRESETS[b.dataset.localPreset];
      const matched = Boolean(p && modalSelectedMode === "vllm" && curUrl === p.url && curModel === p.model);
      b.classList.toggle("active", matched);
    });
  }

  function applyConfigModalMode(mode, saveCurrentDraft = true) {
    const next = mode === "api" || mode === "vllm" ? mode : "demo";
    if (saveCurrentDraft && (modalSelectedMode === "api" || modalSelectedMode === "vllm")) {
      modeDrafts[modalSelectedMode] = {
        url: ($("#cfg-url")?.value || "").trim(),
        model: ($("#cfg-model")?.value || "").trim(),
        key: ($("#cfg-key")?.value || "").trim(),
      };
    }
    modalSelectedMode = next;
    const hiddenInput = $("#cfg-mode");
    if (hiddenInput) hiddenInput.value = next;

    $$("#cfg-mode-seg .seg-btn").forEach((b) => {
      const active = b.dataset.mode === next;
      b.classList.toggle("active", active);
      b.setAttribute("aria-selected", active ? "true" : "false");
    });

    const isOffline = next === "demo";
    const isOnline = next === "api";
    const isLocal = next === "vllm";
    $("#cfg-offline-note")?.classList.toggle("hidden", !isOffline);
    $("#cfg-online-presets")?.classList.toggle("hidden", !isOnline);
    $("#cfg-local-presets")?.classList.toggle("hidden", !isLocal);
    $("#cfg-local-note")?.classList.toggle("hidden", !isLocal);
    $("#cfg-conn-fields")?.classList.toggle("hidden", isOffline);
    $("#btn-test-conn")?.classList.toggle("hidden", isOffline);

    if (!isOffline) {
      const draft = modeDrafts[next] || ENGINE_PRESETS[isOnline ? "qwen" : "vllm"];
      $("#cfg-url").value = draft.url || "";
      $("#cfg-model").value = draft.model || "";
      $("#cfg-key").value = draft.key || "";
      $("#cfg-url").placeholder = isOnline
        ? "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
        : "http://127.0.0.1:8000/v1/chat/completions (或 Jetson 局域网 IP)";
      $("#cfg-model").placeholder = isOnline
        ? "如 qwen-plus / deepseek-chat / Qwen/Qwen2.5-72B-Instruct"
        : "如 scigraph-qwen2.5-7b-grpo / scigraph-7b-grpo";
      const keyLbl = $("#cfg-key-label");
      if (keyLbl) {
        keyLbl.textContent = isOnline
          ? "访问密钥 (API Key，仅暂存内存，不写入代码)"
          : "访问密钥 (选填，本地服务通常留空或填 EMPTY)";
      }
      $("#cfg-key").placeholder = isOnline ? "sk-..." : "EMPTY";
    }
    syncOnlinePresetHighlight();
    $("#cfg-test-msg")?.classList.add("hidden");
  }

  async function fetchStatus(probe = false) {
    const resp = await fetch(`/api/status${probe ? "?probe=true" : ""}`);
    const data = await resp.json();
    state.status = data;
    const eng = data.engine;
    const uiMode = normalizeUiMode(eng.configured_mode, eng.active_mode);
    const pill = $("#open-config-btn");
    const statusText = $("#header-status-text");
    pill.classList.remove("tone-green", "tone-blue", "tone-amber", "tone-neutral");
    if (uiMode === "vllm") {
      pill.classList.add("tone-green");
      statusText.textContent = "本地";
      pill.title = eng.model_name ? `运行模式：本地（${eng.model_name}）` : "运行模式：本地模型服务";
    } else if (uiMode === "api") {
      pill.classList.add("tone-blue");
      statusText.textContent = "在线";
      pill.title = eng.model_name ? `运行模式：在线（${eng.model_name}）` : "运行模式：在线大模型 API";
    } else {
      pill.classList.add("tone-neutral");
      statusText.textContent = "离线";
      pill.title = "运行模式：离线（点击切换离线 / 在线 / 本地）";
    }

    const sel = $("#corpus-select");
    if (sel) {
      sel.innerHTML = data.corpus.available
        .map((c) => `<option value="${esc(c.key)}">${esc(c.key === "full" ? `SciERC 全量 (${c.count})` : `精选演示 (${c.count})`)}</option>`)
        .join("");
      sel.value = data.corpus.default;
    }

    $("#footer-runtime").textContent = `当前已载入 ${data.library_count || 0} 篇文献`;
    const diagLabel =
      uiMode === "demo"
        ? "离线（内置规则与示例库）"
        : `${MODE_LABELS[uiMode]}${eng.short_model ? ` · ${eng.short_model}` : ""}`;
    $("#modal-diag").innerHTML =
      `当前状态：<strong>${esc(diagLabel)}</strong><br/>` +
      `底层组件：${esc(data.server_backend)} ｜ ${esc(eng.graph_backend)} ｜ ${esc(eng.bm25_backend)}`;
  }

  function openConfigModal() {
    if (!state.status) return;
    const eng = state.status.engine;
    const curMode = normalizeUiMode(eng.configured_mode, eng.active_mode);
    if (eng.api_url) {
      if (isLocalEndpointUrl(eng.api_url)) {
        modeDrafts.vllm = {
          url: eng.api_url,
          model: eng.model_name && eng.model_name !== "Demo Replay" ? eng.model_name : ENGINE_PRESETS.vllm.model,
          key: eng.api_key_masked || "",
        };
      } else {
        modeDrafts.api = {
          url: eng.api_url,
          model: eng.model_name && eng.model_name !== "Demo Replay" ? eng.model_name : ENGINE_PRESETS.qwen.model,
          key: eng.api_key_masked || "",
        };
      }
    }
    applyConfigModalMode(curMode, false);
    $("#config-modal").classList.remove("hidden");
  }

  async function testConnection() {
    const box = $("#cfg-test-msg");
    box.className = "test-msg";
    box.textContent = "正在测试连接...";
    box.classList.remove("hidden");
    try {
      const resp = await fetch("/api/test-connection", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          mode: $("#cfg-mode").value,
          api_url: $("#cfg-url").value,
          api_key: $("#cfg-key").value,
          model_name: $("#cfg-model").value,
        }),
      });
      const res = await resp.json();
      if (res.resolved_model && $("#cfg-model")) {
        $("#cfg-model").value = res.resolved_model;
      }
      box.className = `test-msg ${res.ok ? "ok" : "bad"}`;
      box.textContent = res.message || (res.ok ? "连接成功" : "连接失败");
    } catch (err) {
      box.className = "test-msg bad";
      box.textContent = `测试失败：${err.message}`;
    }
  }

  async function saveConfig() {
    const box = $("#cfg-test-msg");
    const mode = $("#cfg-mode").value;
    const payload = { mode };
    if (mode !== "demo") {
      payload.api_url = $("#cfg-url").value.trim();
      payload.api_key = $("#cfg-key").value.trim() || "EMPTY";
      payload.model_name = $("#cfg-model").value.trim();
      modeDrafts[mode] = {
        url: payload.api_url,
        model: payload.model_name,
        key: $("#cfg-key").value.trim(),
      };
    }
    const resp = await fetch("/api/config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const res = await resp.json();
    if (!res.ok) {
      box.className = "test-msg bad";
      box.textContent = res.message || "保存失败";
      box.classList.remove("hidden");
      return;
    }
    state.ideasKey = "";
    state.reviewKey = "";
    await fetchStatus(mode === "vllm");
    $("#config-modal").classList.add("hidden");
    showToast(`已切换至「${MODE_LABELS[mode] || "离线"}」模式`);
  }

  // ==================== VIEW 1: PAPER LIBRARY ====================
  async function loadPapers() {
    const resp = await fetch("/api/papers");
    const data = await resp.json();
    state.packs = data.packs || [];
    state.papers = data.papers || [];
    detectActivePack();
    if (!state.activePaperId || !state.papers.some((p) => p.id === state.activePaperId)) {
      state.activePaperId = state.papers[0]?.id || null;
    }
    renderPackChips();
    renderHomePapers();
    renderLibraryList();
    renderReadingCard();
    if (state.activeView === "compare") renderCompareMatrix();
  }

  function detectActivePack() {
    const packsPresent = new Set(state.papers.map((p) => p.pack));
    if (packsPresent.size === 1) {
      state.activePackId = Array.from(packsPresent)[0];
    } else {
      state.activePackId = "";
    }
  }

  async function applyStarterPack(pid) {
    if (!pid) return;
    const resp = await fetch("/api/papers/load-pack", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ pack_id: pid, replace: true }),
    });
    const res = await resp.json();
    if (res.ok) {
      state.papers = res.papers || [];
      state.activePackId = pid;
      state.homeCategory = "ALL";
      state.activePaperId = state.papers[0]?.id || null;
      state.ideasKey = "";
      state.reviewKey = "";
      closePackMenu();
      renderPackChips();
      renderHomePapers();
      renderLibraryList();
      renderReadingCard();
      if (state.activeView === "compare") renderCompareMatrix();
      if (state.activeView === "studio") onEnterStudio();
      if (state.activeView === "graph") onEnterGraph();
      $("#qa-result-grid")?.classList.add("hidden");
      fetchStatus(false);
      showToast(`已载入示例库（共 ${res.count} 篇）`);
    }
  }

  function closePackMenu() {
    $("#pack-menu-pop")?.classList.add("hidden");
    $("#pack-menu-btn")?.setAttribute("aria-expanded", "false");
  }

  function splitPackShortLabel(shortStr) {
    const raw = String(shortStr || "").trim();
    const m = raw.match(/^(.*?)\s*[（(]([^）)]+)[）)]$/);
    if (m) return { name: m[1].trim(), count: m[2].trim() };
    return { name: raw, count: "" };
  }

  function renderPackChips() {
    const wrap = $("#pack-chips");
    if (wrap) {
      wrap.innerHTML = state.packs
        .map((pk) => {
          const active = state.activePackId === pk.id;
          const parts = splitPackShortLabel(pk.short);
          const checkSvg = active
            ? `<svg viewBox="0 0 24 24" width="13" height="13" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="20 6 9 17 4 12"/></svg>`
            : "";
          return `
        <button class="pack-menu-item ${active ? "active" : ""}" data-pack="${esc(pk.id)}" title="${esc(pk.desc || "")}" role="menuitemradio" aria-checked="${active}" type="button">
          <span>${esc(parts.name)}</span>
          <span class="pmi-right">${parts.count ? `<span>${esc(parts.count)}</span>` : ""}${checkSvg}</span>
        </button>`;
        })
        .join("");
      wrap.onclick = (e) => {
        const btn = e.target.closest(".pack-menu-item");
        if (!btn) return;
        const pid = btn.dataset.pack;
        closePackMenu();
        if (pid) applyStarterPack(pid);
      };
    }
    const sel = $("#pack-select");
    if (sel) {
      const opts = state.packs
        .map((pk) => `<option value="${esc(pk.id)}">示例库：${esc(pk.short)}</option>`)
        .join("");
      sel.innerHTML = (state.activePackId ? "" : `<option value="">当前文献集合</option>`) + opts;
      sel.value = state.activePackId || "";
      sel.onchange = () => { if (sel.value) applyStarterPack(sel.value); };
    }
  }

  function formatVenueYear(venue, year) {
    const v = String(venue || "论文").trim();
    const y = String(year || "").trim();
    if (!y) return v;
    return v.includes(y) ? v : `${v} ${y}`;
  }

  function classifyPaperDomain(p) {
    const blob = [
      p.title,
      p.title_zh,
      p.venue,
      (p.tags || []).join(" "),
      (p.modules || []).join(" "),
      (p.abstract || "").slice(0, 420),
    ]
      .filter(Boolean)
      .join(" ")
      .toLowerCase();

    const rules = [
      ["微调与推理", /\b(lora|qlora|peft|fine-?tun|quantiz|fp8|int4|int8|nf4|vllm|pagedattention|kv\s?cache|distill|prun|serving|inference\s+accel)\b|微调|量化|蒸馏|剪枝|推理加速|分页注意力/],
      ["智能体与图谱", /\b(agent|multi-?agent|rag|retrieval[- ]augmented|knowledge\s+graph|scierc|relation\s+extract|coreference|paperqa|tool[- ]call|hallucinat)\b|智能体|知识图谱|信息抽取|关系抽取|检索增强|矛盾检测/],
      ["高光谱与压缩", /\b(hyperspectral|multispectral|ccsds|jpeg2000|compressed\s+sensing|ctcsn|wavelet|image\s+compression|bitrate|codec)\b|高光谱|图像压缩|压缩感知|小波/],
      ["时序与预测", /\b(time\s+series|forecasting|wind\s+speed|patchtst|itransformer|xlstm|lstm|tvf-?emd|anomaly\s+detection|spatio-?temporal)\b|时序|时间序列|风速|模态分解|预测/],
      ["计算机视觉", /cs\.cv|\b(visual|vision|segmentation|object\s+detect|tracking|diffusion|generative\s+adversarial|\bgan\b|super-?resolution|nerf|gaussian\s+splat|image\s+restor|color\s+image)\b|视觉|分割|目标检测|跟踪|扩散模型/],
      ["大模型与 NLP", /cs\.cl|\b(llm|large\s+language\s+model|language\s+model|transformer|bert|gpt|qwen|nlp|translation|summariz|rlhf|dpo|alignment)\b|大语言模型|大模型|自然语言|对齐/],
      ["机器学习", /cs\.lg|stat\.ml|\b(reinforcement\s+learning|optimization|graph\s+neural|\bgnn\b|federated|bayesian|meta-?learning|contrastive|self-?supervised)\b|强化学习|图神经网络|自监督|联邦学习/],
      ["交叉学科", /cs\.oh|cs\.ro|physics|q-bio|q-fin|\b(medical|clinical|protein|molecule|chemistry|climate|quantum|robot)\b|医学|生物|材料|量子|机器人/],
    ];
    for (const [label, re] of rules) {
      if (re.test(blob)) return label;
    }
    return "其他";
  }

  function refineSingleDomain(domain, papers) {
    const subRuleMap = {
      "时序与预测": [
        ["Transformer", /\b(transformer|patchtst|itransformer|attention)\b|注意力|分块|倒置/],
        ["循环与状态空间", /\b(xlstm|lstm|gru|rnn|mamba|ssm)\b|循环|记忆网络/],
        ["分解混合建模", /\b(emd|vmd|tvf-?emd|wavelet|decompos|hybrid|wind)\b|分解|分频|异构/],
      ],
      "高光谱与压缩": [
        ["深度压缩重建", /\b(deep|network|net|neural|attention|wavelet|ctcsn|mwc-?net|autoencoder|transformer)\b|深度|网络|注意力|小波/],
        ["经典与星载标准", /\b(pca|jpeg2000|ccsds|lossless|near-?lossless|standard|transform\s+coding)\b|经典|星载|标准|无损/],
      ],
    };
    const subRules = subRuleMap[domain];
    if (!subRules) return null;
    const mapped = new Map();
    const seen = new Set();
    for (const p of papers) {
      const blob = `${p.title || ""} ${p.title_zh || ""} ${(p.tags || []).join(" ")}`.toLowerCase();
      let chosen = "其他";
      for (const [label, re] of subRules) {
        if (re.test(blob)) {
          chosen = label;
          break;
        }
      }
      mapped.set(p.id, chosen);
      seen.add(chosen);
    }
    return seen.size >= 2 ? mapped : null;
  }

  function buildHomeCategories(papers) {
    const paperCat = new Map();
    const counts = new Map();
    for (const p of papers) {
      const cat = classifyPaperDomain(p);
      paperCat.set(p.id, cat);
      counts.set(cat, (counts.get(cat) || 0) + 1);
    }

    // Sub-divide when all papers share one homogeneous domain so filters remain helpful
    if (counts.size === 1 && papers.length >= 2) {
      const onlyDomain = Array.from(counts.keys())[0];
      const refined = refineSingleDomain(onlyDomain, papers);
      if (refined) {
        paperCat.clear();
        counts.clear();
        for (const [pid, cat] of refined.entries()) {
          paperCat.set(pid, cat);
          counts.set(cat, (counts.get(cat) || 0) + 1);
        }
      }
    }

    let sorted = Array.from(counts.entries()).sort((a, b) => {
      if (a[0] === "其他") return 1;
      if (b[0] === "其他") return -1;
      return b[1] - a[1];
    });

    // Keep the underline tab row concise (at most 5 specific categories + 其他)
    if (sorted.length > 6) {
      const keep = new Set(sorted.filter(([k]) => k !== "其他").slice(0, 5).map(([k]) => k));
      let otherCount = 0;
      for (const [pid, cat] of paperCat.entries()) {
        if (!keep.has(cat)) {
          paperCat.set(pid, "其他");
          otherCount += 1;
        }
      }
      sorted = sorted.filter(([k]) => keep.has(k));
      if (otherCount > 0) sorted.push(["其他", otherCount]);
    }

    const tabs = [{ key: "ALL", label: "全部", count: papers.length }];
    for (const [label, count] of sorted) {
      tabs.push({ key: label, label, count });
    }
    return { tabs, paperCat };
  }

  function renderHomeMentionBar() {
    const bar = $("#home-mention-bar");
    if (!bar) return;
    const validIds = state.homeMentionIds.filter((id) => state.papers.some((p) => p.id === id));
    state.homeMentionIds = validIds;
    if (!validIds.length) {
      bar.classList.add("hidden");
      bar.innerHTML = "";
      return;
    }
    bar.classList.remove("hidden");
    bar.innerHTML = validIds
      .map((id) => {
        const idx = state.papers.findIndex((p) => p.id === id);
        const p = state.papers[idx];
        const tag = getPaperShortName(p) || getPaperDisplayLabel(p, 12);
        return `<span class="home-mention-chip" data-mpid="${esc(id)}"><span class="hmc-idx mono">[${idx + 1}]</span><span>@${esc(tag)}</span><button class="hmc-remove" data-rm-mention="${esc(id)}" type="button" aria-label="移除 ${esc(tag)}">×</button></span>`;
      })
      .join("");
    bar.onclick = (e) => {
      const rm = e.target.closest("[data-rm-mention]");
      if (!rm) return;
      const pid = rm.dataset.rmMention;
      state.homeMentionIds = state.homeMentionIds.filter((x) => x !== pid);
      renderHomeMentionBar();
      $("#home-prompt-input")?.focus();
    };
  }

  function closeHomeMentionPop() {
    const pop = $("#home-mention-pop");
    if (pop) pop.classList.add("hidden");
    state.homeMentionRange = null;
    state.homeMentionItems = [];
    state.homeMentionActiveIdx = 0;
  }

  function renderHomeMentionPopList() {
    const pop = $("#home-mention-pop");
    if (!pop) return;
    const items = state.homeMentionItems || [];
    if (!items.length) {
      pop.innerHTML = `<div class="hmp-empty">未找到匹配的已导入论文</div>`;
      pop.classList.remove("hidden");
      return;
    }
    pop.innerHTML =
      `<div class="hmp-head"><span>指定参与本次分析的论文</span><span class="mono">↑↓ · Enter</span></div>` +
      items
        .map(({ p, i }, li) => {
          const shortName = getPaperShortName(p) || (p.title_zh || p.title || "").slice(0, 18);
          const venue = formatVenueYear(p.venue, p.year);
          const sub = p.title_zh || p.title || "";
          const active = li === state.homeMentionActiveIdx;
          return `<button class="hmp-item ${active ? "active" : ""}" data-mli="${li}" role="option" aria-selected="${active}" type="button">
            <span class="hmp-idx mono">${i + 1}</span>
            <span class="hmp-main">
              <span class="hmp-top"><span class="hmp-name">${esc(shortName)}</span>${venue ? `<span class="hmp-venue mono">${esc(venue)}</span>` : ""}</span>
              <span class="hmp-sub">${esc(sub)}</span>
            </span>
          </button>`;
        })
        .join("");
    pop.classList.remove("hidden");
    const activeEl = pop.querySelector(".hmp-item.active");
    if (activeEl) activeEl.scrollIntoView({ block: "nearest" });
  }

  function updateHomeMentionPop() {
    const ta = $("#home-prompt-input");
    if (!ta || !state.papers.length) {
      closeHomeMentionPop();
      return;
    }
    const pos = ta.selectionStart ?? ta.value.length;
    const before = ta.value.slice(0, pos);
    const m = before.match(/(?:^|[\s，。？！；：,?!;:()（）])@([^\s@，。？！；：,?!;:()（）]{0,24})$/);
    if (!m) {
      closeHomeMentionPop();
      return;
    }
    const query = (m[1] || "").trim().toLowerCase();
    const atPos = pos - (m[1] || "").length - 1;
    const matches = state.papers
      .map((p, i) => ({ p, i }))
      .filter(({ p, i }) => {
        if (!query) return true;
        const blob = `${i + 1} ${getPaperShortName(p) || ""} ${p.title || ""} ${p.title_zh || ""} ${(p.tags || []).join(" ")}`.toLowerCase();
        return blob.includes(query);
      })
      .slice(0, 8);
    state.homeMentionRange = { start: atPos, end: pos };
    state.homeMentionItems = matches;
    state.homeMentionActiveIdx = 0;
    renderHomeMentionPopList();
  }

  function insertHomeMention(entry) {
    const ta = $("#home-prompt-input");
    if (!ta || !entry || !state.homeMentionRange) return;
    const { p, i } = entry;
    const label = getPaperShortName(p) || `[${i + 1}]`;
    const token = `@${label} `;
    const { start, end } = state.homeMentionRange;
    ta.value = ta.value.slice(0, start) + token + ta.value.slice(end);
    const nextPos = start + token.length;
    ta.focus();
    ta.setSelectionRange(nextPos, nextPos);
    if (!state.homeMentionIds.includes(p.id)) {
      state.homeMentionIds.push(p.id);
    }
    renderHomeMentionBar();
    closeHomeMentionPop();
  }

  function closeStudioExportMenu() {
    const pop = $("#studio-export-pop");
    const btn = $("#studio-export-btn");
    if (pop) pop.classList.add("hidden");
    if (btn) btn.setAttribute("aria-expanded", "false");
  }

  function renderHomePapers() {
    const grid = $("#home-paper-grid");
    const tabsEl = $("#home-cat-tabs");
    if (!grid) return;
    renderHomeMentionBar();

    const { tabs, paperCat } = buildHomeCategories(state.papers);
    if (state.homeCategory !== "ALL" && !tabs.some((t) => t.key === state.homeCategory)) {
      state.homeCategory = "ALL";
    }

    if (tabsEl) {
      tabsEl.innerHTML = tabs
        .map((t) => {
          const active = state.homeCategory === t.key;
          return `<button class="home-cat-tab ${active ? "active" : ""}" data-hcat="${esc(t.key)}" role="tab" aria-selected="${active}" type="button"><span>${esc(t.label)}</span><span class="hct-cnt">${t.count}</span></button>`;
        })
        .join("");
      tabsEl.onclick = (e) => {
        const btn = e.target.closest(".home-cat-tab");
        if (!btn) return;
        const nextCat = btn.dataset.hcat || "ALL";
        if (nextCat === state.homeCategory) return;
        state.homeCategory = nextCat;
        renderHomePapers();
      };
    }

    updateHomePlaceholder();
    renderAgentScope();
    if (!state.chatMessages.length) renderChatThread();
    const visibleItems = state.papers
      .map((p, i) => ({ p, i }))
      .filter(({ p }) => state.homeCategory === "ALL" || paperCat.get(p.id) === state.homeCategory);

    if (!visibleItems.length) {
      grid.innerHTML = `<button class="home-paper-add" id="home-card-add" type="button">
        <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><line x1="12" y1="5" x2="12" y2="19"/><line x1="5" y1="12" x2="19" y2="12"/></svg>
        <span>导入新论文</span>
      </button>`;
    } else {
      grid.innerHTML = visibleItems
        .map(({ p, i }) => {
          const selected = p.selected !== false;
          const shortName = getPaperShortName(p);
          const snippet = (p.zh_summary || p.problem || p.abstract || "").replace(/\s+/g, " ").trim();
          const headingHtml = shortName
            ? `<span class="hpc-short">${esc(shortName)}</span><span class="hpc-title hpc-title-sub">${esc(p.title_zh || p.title)}</span>`
            : `<span class="hpc-title">${esc(p.title_zh || p.title)}</span>`;
          return `
          <article class="home-paper-card ${selected ? "" : "unselected"}" data-open-paper="${esc(p.id)}" role="button" tabindex="0" aria-label="速读 ${esc(p.title_zh || p.title)}">
            <span class="hpc-meta">[${i + 1}] ${esc(formatVenueYear(p.venue, p.year))}</span>
            ${headingHtml}
            <span class="hpc-sub">${esc(snippet.slice(0, 52))}</span>
            <div class="hpc-actions" role="group" aria-label="快捷操作">
              <button class="hpc-act-btn" data-card-act="read" data-pid="${esc(p.id)}" type="button">速读</button>
              <button class="hpc-act-btn pri" data-card-act="ask" data-pid="${esc(p.id)}" type="button">追问</button>
              <button class="hpc-act-btn" data-card-act="compare" data-pid="${esc(p.id)}" type="button">对比</button>
            </div>
          </article>`;
        })
        .join("");
    }
    const openHomePaper = async (pid, action = "read") => {
      const target = state.papers.find((x) => x.id === pid);
      if (!target) return;
      state.activePaperId = pid;
      if (action === "compare") {
        if (target.selected === false) {
          target.selected = true;
          await fetch("/api/papers/select", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ paper_id: pid, selected: true }),
          }).catch(() => {});
          renderHomePapers();
        }
        renderLibraryList();
        renderCompareMatrix();
        switchView("compare");
        requestAnimationFrame(() => {
          const row = $(`#cmp-tbody tr[data-pid="${CSS.escape(pid)}"]`);
          if (row) {
            row.scrollIntoView({ behavior: "smooth", block: "nearest" });
            row.classList.remove("cmp-row-flash");
            void row.offsetWidth;
            row.classList.add("cmp-row-flash");
          }
        });
        return;
      }
      state.paperDetailMode = "card";
      if (action === "ask") {
        state.chatScope = "current";
        state.rightUserOverride = true;
        renderLibraryList();
        renderReadingCard();
        renderAgentScope();
        switchView("library");
        state.rightOpen = true;
        updateShellLayout();
        $("#chat-input")?.focus();
        return;
      }
      state.rightOpen = false;
      state.rightUserOverride = false;
      renderLibraryList();
      renderReadingCard();
      switchView("library");
    };
    grid.onclick = (e) => {
      if (e.target.closest("#home-card-add")) {
        openImportModal("upload");
        return;
      }
      const actBtn = e.target.closest("[data-card-act]");
      if (actBtn) {
        e.stopPropagation();
        openHomePaper(actBtn.dataset.pid, actBtn.dataset.cardAct);
        return;
      }
      const card = e.target.closest("[data-open-paper]");
      if (!card) return;
      openHomePaper(card.dataset.openPaper, "read");
    };
    grid.onkeydown = (e) => {
      if (e.key !== "Enter" && e.key !== " ") return;
      if (e.target.closest("[data-card-act]")) return;
      const card = e.target.closest("[data-open-paper]");
      if (!card) return;
      e.preventDefault();
      openHomePaper(card.dataset.openPaper, "read");
    };
  }

  function renderLibraryList() {
    const q = ($("#lib-filter-input").value || "").trim().toLowerCase();
    const selCount = state.papers.filter((p) => p.selected !== false).length;
    $("#lib-selected-stat").textContent = `已勾选 ${selCount} / ${state.papers.length} 篇`;
    renderAgentScope();

    const filtered = state.papers.filter((p) => {
      if (!q) return true;
      const blob = `${p.title} ${p.title_zh || ""} ${p.authors || ""} ${(p.tags || []).join(" ")} ${p.venue || ""}`.toLowerCase();
      return blob.includes(q);
    });

    const box = $("#lib-list");
    if (!filtered.length) {
      box.innerHTML = `<div class="muted-text" style="padding:24px;text-align:center;">暂无匹配论文，可点上方 + 号或回首页导入。</div>`;
      return;
    }

    box.innerHTML = filtered
      .map((p) => {
        const checked = p.selected !== false ? "checked" : "";
        const active = p.id === state.activePaperId ? "active" : "";
        const tags = (p.tags || []).slice(0, 3).map((t) => `<span class="mini-tag">${esc(t)}</span>`).join("");
        return `
        <div class="paper-item ${active}" data-pid="${esc(p.id)}">
          <input type="checkbox" ${checked} data-chk="${esc(p.id)}" title="勾选后参与对比、问答、综述与创新点挖掘" />
          <div class="paper-item-body">
            <div class="paper-item-meta">
              <span class="mono">${esc(formatVenueYear(p.venue, p.year))}</span>
              <button class="paper-del-btn" data-del="${esc(p.id)}" type="button" title="从论文库移除">✕</button>
            </div>
            <div class="paper-item-title">${esc(p.title_zh || p.title)}</div>
            <div class="paper-item-en">${esc(p.title)}</div>
            <div class="paper-item-tags">${tags}</div>
          </div>
        </div>`;
      })
      .join("");

    box.onclick = async (e) => {
      const delBtn = e.target.closest("[data-del]");
      if (delBtn) {
        e.stopPropagation();
        const pid = delBtn.dataset.del;
        const resp = await fetch("/api/papers/delete", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ paper_id: pid }),
        });
        const res = await resp.json();
        state.papers = res.papers || [];
        if (state.activePaperId === pid) state.activePaperId = state.papers[0]?.id || null;
        state.ideasKey = "";
        state.reviewKey = "";
        detectActivePack();
        renderPackChips();
        renderLibraryList();
        renderReadingCard();
        showToast("已移除该论文");
        return;
      }
      const chk = e.target.closest("input[data-chk]");
      if (chk) {
        e.stopPropagation();
        const pid = chk.dataset.chk;
        const p = state.papers.find((x) => x.id === pid);
        if (p) p.selected = chk.checked;
        await fetch("/api/papers/select", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ paper_id: pid, selected: chk.checked }),
        });
        state.ideasKey = "";
        state.reviewKey = "";
        renderHomePapers();
        renderLibraryList();
        if (state.activeView === "compare") renderCompareMatrix();
        if (state.activeView === "studio") onEnterStudio();
        if (state.activeView === "graph") onEnterGraph();
        return;
      }
      const item = e.target.closest(".paper-item");
      if (item) {
        const changed = state.activePaperId !== item.dataset.pid;
        state.activePaperId = item.dataset.pid;
        renderLibraryList();
        renderReadingCard();
        if (changed && state.activeView === "library") {
          const sheet = $("#lib-detail");
          if (sheet) {
            sheet.classList.remove("paper-swap");
            void sheet.offsetWidth;
            sheet.classList.add("paper-swap");
          }
        }
        if (state.activeView !== "library") {
          switchView("library");
        } else if (window.innerWidth <= 1180) {
          state.leftOpen = false;
          updateShellLayout();
        }
      }
    };
  }

  function renderReadingCard() {
    const detail = $("#lib-detail");
    const p = state.papers.find((x) => x.id === state.activePaperId);
    if (!p) {
      detail.innerHTML = `<div class="empty-state">当前论文库为空，点击上方「上传 PDF / TXT」「搜 arXiv 真论文」或一键载入主题论文包。</div>`;
      return;
    }

    const modulesHtml = (p.modules || []).map((m) => `<span class="mod-pill">${esc(m)}</span>`).join("");
    const strHtml = (p.strengths || []).map((s) => `<li>${esc(s)}</li>`).join("") || "<li>见方法概述</li>";
    const limHtml = (p.limitations || []).map((s) => `<li>${esc(s)}</li>`).join("") || "<li>暂无显式记录</li>";
    const triplesHtml = (p.triples || [])
      .map(
        (tr) => `
      <span class="rc-triple-chip">
        <strong style="color:#1e4388;">${esc(tr.head)}</strong>
        ${relBadgeHtml(tr.relation, "zh")}
        <strong style="color:#047857;">${esc(tr.tail)}</strong>
      </span>`
      )
      .join("");

    detail.innerHTML = `
      <div class="doc-top-bar">
        <div class="doc-meta-line">
          <span>${esc(formatVenueYear(p.venue, p.year))}</span>
          ${p.arxiv_id ? `<span>/</span><span class="mono">arXiv:${esc(p.arxiv_id)}</span>` : ""}
          ${p.has_full_text ? `<span class="verified-chip">全文 ${Math.round((p.full_text_chars || 0) / 100) / 10}k 字</span>` : ""}
        </div>
        <div class="doc-actions">
          ${p.url ? `<a class="btn btn-sm btn-secondary" href="${esc(p.url)}" target="_blank" rel="noopener noreferrer" style="text-decoration:none;">原文链接</a>` : ""}
          <button class="btn btn-sm btn-secondary" id="rc-copy-bib" type="button">复制 BibTeX</button>
          <button class="btn btn-sm btn-primary" id="rc-ask-agent" type="button">问问AI科研助手</button>
        </div>
      </div>

      <h1 class="doc-title-zh">${esc(p.title_zh || p.title)}</h1>
      ${p.title_zh && p.title_zh !== p.title ? `<div class="doc-title-en">${esc(p.title)}</div>` : ""}
      ${p.authors ? `<div class="doc-authors-line">${esc(p.authors.slice(0, 88))}${p.authors.length > 88 ? "…" : ""}</div>` : ""}

      <div class="doc-underline-tabs" id="rc-mode-seg" role="tablist">
        <button class="doc-utab ${state.paperDetailMode === "card" ? "active" : ""}" data-pmode="card" type="button">结构化速读</button>
        <button class="doc-utab ${state.paperDetailMode === "sections" ? "active" : ""}" data-pmode="sections" type="button">章节与原文定位</button>
        <button class="doc-utab ${state.paperDetailMode === "abstract" ? "active" : ""}" data-pmode="abstract" type="button">原始英文摘要</button>
        <button class="doc-utab ${state.paperDetailMode === "bibtex" ? "active" : ""}" data-pmode="bibtex" type="button">BibTeX</button>
      </div>

      <div id="rc-card-pane" class="${state.paperDetailMode === "card" ? "" : "hidden"}">
        <div class="doc-tldr"><strong>一句话看懂：</strong>${esc(p.zh_summary || "")}</div>

        <div class="doc-grid">
          <div>
            <div class="doc-field-label">要解决的核心痛点</div>
            <p class="doc-field-body">${esc(p.problem || "")}</p>
          </div>
          <div>
            <div class="doc-field-label">核心方法与思路</div>
            <p class="doc-field-body">${esc(p.method || "")}</p>
          </div>
          <div>
            <div class="doc-field-label">数据集与实验场景</div>
            <p class="doc-field-body">${esc(p.datasets || "")}</p>
          </div>
          <div>
            <div class="doc-field-label">关键实测结果</div>
            <p class="doc-field-body">${esc(p.metrics || "")}</p>
          </div>
        </div>

        ${modulesHtml ? `<div class="doc-modules"><span class="doc-field-label" style="margin:0;">可复用模块</span>${modulesHtml}</div>` : ""}

        <div class="doc-grid last">
          <div>
            <div class="doc-field-label ok">主要优势与亮点</div>
            <ul class="doc-field-list">${strHtml}</ul>
          </div>
          <div>
            <div class="doc-field-label warn">局限与不足（创新突破口）</div>
            <ul class="doc-field-list">${limHtml}</ul>
          </div>
        </div>

        ${triplesHtml ? `<div style="margin-top:22px;padding-top:18px;border-top:1px solid var(--border);"><div class="doc-field-label">核心概念关系（可在「关系图谱」中跨篇查看）</div><div class="rc-triples">${triplesHtml}</div></div>` : ""}
      </div>

      <div id="rc-sections-pane" class="${state.paperDetailMode === "sections" ? "" : "hidden"}">
        <div class="sec-toolbar">
          <div class="search-row">
            <input id="sec-search-input" type="text" style="flex:1;padding:7px 11px;" value="${esc(state.sectionQuery)}" placeholder="在本文各章节内搜索定位关键词（支持中英文自动扩展，如：量化、ablation、limitation）" />
            <button class="btn btn-sm btn-primary" id="btn-sec-search" type="button">定位关键词</button>
            <button class="icon-btn" id="btn-sec-clear" type="button">重置</button>
          </div>
          <div class="sec-meta-line" id="sec-meta-line">正在加载章节索引...</div>
          <div class="sec-cat-pills" id="sec-cat-pills"></div>
        </div>
        <div class="sec-list" id="sec-list"></div>
      </div>

      <div id="rc-abstract-pane" class="${state.paperDetailMode === "abstract" ? "" : "hidden"}">
        <p class="doc-raw-block">${esc(p.abstract || "暂无原始英文摘要。")}</p>
      </div>

      <div id="rc-bibtex-pane" class="${state.paperDetailMode === "bibtex" ? "" : "hidden"}">
        <pre class="code-box mono" style="font-size:12.4px;">${esc(p.bibtex || "")}</pre>
      </div>`;

    $("#rc-copy-bib").addEventListener("click", () => copyText(p.bibtex || "", "已复制该篇 BibTeX"));
    $("#rc-mode-seg").addEventListener("click", (e) => {
      const b = e.target.closest("[data-pmode]");
      if (!b) return;
      state.paperDetailMode = b.dataset.pmode;
      state.sectionCat = "all";
      renderReadingCard();
    });
    renderAgentScope();
    $("#rc-ask-agent").addEventListener("click", () => {
      state.chatScope = "current";
      renderAgentScope();
      state.rightOpen = true;
      if (window.innerWidth >= 1180) state.rightUserOverride = true;
      updateShellLayout();
      $("#chat-input")?.focus();
    });
    if (state.paperDetailMode === "sections") {
      const doSearch = () => {
        state.sectionQuery = ($("#sec-search-input")?.value || "").trim();
        loadPaperSections(p);
      };
      $("#btn-sec-search").addEventListener("click", doSearch);
      $("#sec-search-input").addEventListener("keydown", (e) => { if (e.key === "Enter") doSearch(); });
      $("#btn-sec-clear").addEventListener("click", () => {
        state.sectionQuery = "";
        state.sectionCat = "all";
        const inp = $("#sec-search-input");
        if (inp) inp.value = "";
        loadPaperSections(p);
      });
      loadPaperSections(p);
    }
  }

  function highlightTermsHtml(text, terms) {
    let html = esc(text || "");
    const cleanTerms = (terms || []).filter((t) => t && t.length >= 1).sort((a, b) => b.length - a.length);
    if (!cleanTerms.length) return html;
    const escapedRx = cleanTerms.map((t) => esc(t).replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
    try {
      const rx = new RegExp(`(${escapedRx.join("|")})`, "gi");
      html = html.replace(rx, `<mark class="sec-mark">$1</mark>`);
    } catch (_) {
      return html;
    }
    return html;
  }

  async function loadPaperSections(paper) {
    const listEl = $("#sec-list");
    const metaEl = $("#sec-meta-line");
    const pillsEl = $("#sec-cat-pills");
    if (!listEl) return;
    listEl.innerHTML = `<div class="muted-text" style="padding:18px;text-align:center;">正在切分与定位章节...</div>`;
    try {
      const resp = await fetch("/api/papers/sections", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          paper_id: paper.id,
          query: state.sectionQuery,
          category: state.sectionCat,
        }),
      });
      const data = await resp.json();
      if (!data.ok) {
        listEl.innerHTML = `<div class="muted-text" style="padding:18px;">${esc(data.error || "加载失败")}</div>`;
        return;
      }
      const hitInfo = data.query
        ? `命中 <strong>${data.total_hits}</strong> 处` + (data.zh_expanded?.length ? `（已扩展英文词：${esc(data.zh_expanded.join(", "))}）` : "")
        : `共 ${data.sections.length} 个分节`;
      metaEl.innerHTML = `<span>解析方式：<strong>${esc(data.parse_label)}</strong></span><span>${hitInfo}</span>`;

      pillsEl.innerHTML = (data.categories || [])
        .map(
          (c) => `<button class="chip ${state.sectionCat === c.key ? "active" : ""}" data-scat="${esc(c.key)}" type="button">${esc(c.label)} <span class="chip-tag">${c.count}</span></button>`
        )
        .join("");
      pillsEl.onclick = (e) => {
        const b = e.target.closest("[data-scat]");
        if (!b) return;
        state.sectionCat = b.dataset.scat;
        loadPaperSections(paper);
      };

      if (!data.sections.length) {
        listEl.innerHTML = `<div class="muted-text" style="padding:20px;text-align:center;">该分类下暂无内容，请切换「全部章节」。</div>`;
        return;
      }
      listEl.innerHTML = data.sections
        .map(
          (s) => `
        <div class="sec-card ${s.hit_count > 0 ? "has-hit" : ""}">
          <div class="sec-card-head">
            <div class="sec-card-title">
              <span class="mono muted-text">§${s.index}</span>
              <span>${esc(s.title)}</span>
              ${s.hit_count > 0 ? `<span class="sec-hit-badge">命中 ${s.hit_count} 处</span>` : ""}
            </div>
            <div style="display:flex;align-items:center;gap:6px;">
              <span class="mono muted-text" style="font-size:10.8px;">${s.char_count} 字</span>
              <button class="icon-btn" data-ask-sec="${esc(s.title)}" type="button" style="font-size:11px;padding:2px 8px;">追问此章</button>
            </div>
          </div>
          ${(s.paragraphs || [s.text]).map((para) => `<p class="sec-para">${highlightTermsHtml(para, data.highlight_terms)}</p>`).join("")}
        </div>`
        )
        .join("");
      listEl.onclick = (e) => {
        const b = e.target.closest("[data-ask-sec]");
        if (!b) return;
        const label = getPaperShortName(paper) || paper.title_zh || paper.title;
        jumpToAgentWithPrompt(`请帮我详细解释《${label}》中「${b.dataset.askSec}」这一部分的关键要点与可借鉴之处。`, "current");
      };
    } catch (err) {
      listEl.innerHTML = `<div class="muted-text" style="padding:18px;">章节加载异常：${esc(err.message)}</div>`;
    }
  }

  function jumpToAgentWithPrompt(promptText, scopeOverride = null) {
    if (state.activeView === "home") {
      switchView("library");
    }
    if (scopeOverride) {
      state.chatScope = scopeOverride;
      renderAgentScope();
    }
    state.rightOpen = true;
    state.rightUserOverride = true;
    updateShellLayout();
    const inp = $("#chat-input");
    if (inp) {
      inp.value = promptText;
      inp.focus();
    }
    sendAgentChat(promptText, scopeOverride);
  }

  // -------------------- Import Modal (PDF / arXiv / Paste) --------------------
  function openImportModal(tabName = "upload") {
    $("#import-modal").classList.remove("hidden");
    switchImportTab(tabName);
    ["up-msg", "arxiv-msg", "paste-msg"].forEach((id) => $(`#${id}`).classList.add("hidden"));
  }

  function switchImportTab(name) {
    $$("#import-tabs .subtab").forEach((b) => b.classList.toggle("active", b.dataset.itab === name));
    $$(".imp-pane").forEach((p) => p.classList.toggle("active", p.id === `imp-${name}`));
  }

  function setPendingFile(file) {
    if (!file) return;
    state.pendingFile = file;
    $("#selected-file-name").textContent = `已选：${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
  }

  async function submitUpload() {
    const msg = $("#up-msg");
    if (!state.pendingFile) {
      msg.className = "test-msg bad";
      msg.textContent = "请先选择一个 .pdf、.txt 或 .md 文件。";
      msg.classList.remove("hidden");
      return;
    }
    const btn = $("#btn-submit-upload");
    btn.disabled = true;
    btn.textContent = "解析中...";
    msg.classList.add("hidden");

    try {
      const b64 = await new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(String(reader.result || ""));
        reader.onerror = () => reject(new Error("文件读取失败"));
        reader.readAsDataURL(state.pendingFile);
      });
      const resp = await fetch("/api/papers/upload", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          filename: state.pendingFile.name,
          content_base64: b64,
          title: $("#up-title").value.trim(),
          authors: $("#up-authors").value.trim(),
          year: Number($("#up-year").value) || 2026,
        }),
      });
      const res = await resp.json();
      if (!res.ok) {
        msg.className = "test-msg bad";
        msg.textContent = res.error || "解析失败";
        msg.classList.remove("hidden");
        return;
      }
      state.activePaperId = res.paper.id;
      state.pendingFile = null;
      $("#selected-file-name").textContent = "";
      $("#up-title").value = "";
      state.ideasKey = "";
      state.reviewKey = "";
      await loadPapers();
      await fetchStatus(false);
      $("#import-modal").classList.add("hidden");
      showToast(res.warning ? `已导入（${res.parser}），提示：安装 pypdf 可更精准` : `成功导入论文：${res.paper.title_zh}`);
    } catch (err) {
      msg.className = "test-msg bad";
      msg.textContent = `上传异常：${err.message}`;
      msg.classList.remove("hidden");
    } finally {
      btn.disabled = false;
      btn.textContent = "解析并加入论文库";
    }
  }

  async function runArxivSearch(qOverride = null) {
    const input = $("#arxiv-query-input");
    if (qOverride !== null) input.value = qOverride;
    const q = input.value.trim();
    const msg = $("#arxiv-msg");
    const box = $("#arxiv-results");
    if (!q) return;

    const btn = $("#btn-search-arxiv");
    btn.disabled = true;
    btn.textContent = "搜索中...";
    msg.classList.add("hidden");
    box.innerHTML = `<div class="muted-text" style="padding:20px;text-align:center;">正在检索 arXiv 实时论文库...</div>`;

    try {
      const resp = await fetch("/api/arxiv/search", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: q, max_results: 6 }),
      });
      const res = await resp.json();
      if (!res.ok) {
        msg.className = "test-msg bad";
        msg.textContent = res.error || "检索失败";
        msg.classList.remove("hidden");
        box.innerHTML = "";
        return;
      }
      if (!res.results.length) {
        box.innerHTML = `<div class="muted-text" style="padding:20px;text-align:center;">未找到相关论文，请换个英文关键词试试。</div>`;
        return;
      }
      box.innerHTML = res.results
        .map(
          (r, i) => `
        <div class="arxiv-card">
          <div class="arxiv-card-top">
            <div class="arxiv-title">${esc(r.title)}</div>
            <button class="btn btn-sm btn-primary" data-imp-arxiv="${i}" type="button">一键入库</button>
          </div>
          <div class="arxiv-meta mono">${esc(r.published)} · arXiv:${esc(r.arxiv_id)} · ${esc(r.authors.slice(0, 90))}${r.authors.length > 90 ? "…" : ""}</div>
          <div class="arxiv-abs">${esc(r.abstract)}</div>
        </div>`
        )
        .join("");

      box.onclick = async (e) => {
        const b = e.target.closest("[data-imp-arxiv]");
        if (!b || b.disabled) return;
        const item = res.results[Number(b.dataset.impArxiv)];
        b.disabled = true;
        b.textContent = "解析中...";
        try {
          const addResp = await fetch("/api/papers/add", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ ...item, source_type: "arxiv" }),
          });
          const addRes = await addResp.json();
          if (addRes.ok) {
            b.textContent = "✓ 已入库";
            state.activePaperId = addRes.paper.id;
            state.ideasKey = "";
            state.reviewKey = "";
            await loadPapers();
            await fetchStatus(false);
            showToast(`已导入 arXiv:${item.arxiv_id}`);
          } else {
            b.disabled = false;
            b.textContent = "重试";
          }
        } catch (_) {
          b.disabled = false;
          b.textContent = "重试";
        }
      };
    } catch (err) {
      msg.className = "test-msg bad";
      msg.textContent = `请求异常：${err.message}`;
      msg.classList.remove("hidden");
      box.innerHTML = "";
    } finally {
      btn.disabled = false;
      btn.textContent = "搜索 arXiv";
    }
  }

  async function submitPaste() {
    const title = $("#paste-title").value.trim();
    const abstract = $("#paste-abstract").value.trim();
    const msg = $("#paste-msg");
    if (!title && abstract.length < 20) {
      msg.className = "test-msg bad";
      msg.textContent = "请填写论文标题并粘贴摘要内容。";
      msg.classList.remove("hidden");
      return;
    }
    const venueRaw = $("#paste-venue").value.trim();
    const ym = venueRaw.match(/(19|20)\d{2}/);
    const year = ym ? Number(ym[0]) : 2026;
    const btn = $("#btn-submit-paste");
    btn.disabled = true;
    btn.textContent = "生成速读卡...";
    try {
      const resp = await fetch("/api/papers/add", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          title,
          abstract,
          authors: $("#paste-authors").value.trim(),
          venue: venueRaw || "用户粘贴",
          year,
          source_type: "paste",
        }),
      });
      const res = await resp.json();
      if (!res.ok) {
        msg.className = "test-msg bad";
        msg.textContent = res.error || "导入失败";
        msg.classList.remove("hidden");
        return;
      }
      state.activePaperId = res.paper.id;
      $("#paste-title").value = "";
      $("#paste-abstract").value = "";
      state.ideasKey = "";
      state.reviewKey = "";
      await loadPapers();
      await fetchStatus(false);
      $("#import-modal").classList.add("hidden");
      showToast(`已生成速读卡（${res.engine_used}）`);
    } finally {
      btn.disabled = false;
      btn.textContent = "生成速读卡并入库";
    }
  }

  // ==================== VIEW 2: COMPARISON MATRIX & RAG Q&A ====================
  function renderCompareMatrix() {
    const papers = getSelectedPapers();
    $("#cmp-sel-badge").textContent = `已选 ${papers.length} 篇`;
    const tbody = $("#cmp-tbody");
    if (!papers.length) {
      tbody.innerHTML = `<tr><td colspan="6" class="muted-text" style="text-align:center;padding:24px;">暂无论文，请先在「论文库」导入或载入论文包。</td></tr>`;
      return;
    }
    tbody.innerHTML = papers
      .map((p, i) => {
        const mods = (p.modules || []).slice(0, 3).map((m) => `<span class="mini-tag">${esc(m)}</span>`).join(" ");
        const lim = (p.limitations || []).slice(0, 2).map((l) => `• ${esc(l)}`).join("<br/>");
        const fullTitle = p.title_zh || p.title || "";
        const shortTitle = getPaperDisplayLabel(p, 10);
        const yearOnly = p.year ? String(p.year) : formatVenueYear(p.venue, p.year);
        return `
        <tr data-pid="${esc(p.id)}">
          <td class="mono" style="font-weight:700;color:#1e4388;">[${i + 1}]</td>
          <td>
            <div class="cmp-title-full">${esc(fullTitle)}</div>
            <div class="cmp-title-short" title="${esc(fullTitle)}">${esc(shortTitle)}</div>
            <div class="mono muted-text cmp-meta-full">${esc(formatVenueYear(p.venue, p.year))}</div>
            <div class="mono muted-text cmp-meta-short">${esc(yearOnly)}</div>
          </td>
          <td>${esc(p.problem || "")}</td>
          <td>
            <div>${esc(p.method || "")}</div>
            <div style="margin-top:5px;display:flex;flex-wrap:wrap;gap:3px;">${mods}</div>
          </td>
          <td>
            <div style="font-size:11.5px;color:#6b6e76;margin-bottom:3px;"><strong>数据：</strong>${esc(p.datasets || "")}</div>
            <div>${esc(p.metrics || "")}</div>
          </td>
          <td class="cmp-lim-cell">${lim || "—"}</td>
        </tr>`;
      })
      .join("");
    requestAnimationFrame(syncCompareScrollCue);
  }

  function syncCompareScrollCue() {
    const pane = $("#cmp-matrix-pane");
    const sc = pane?.querySelector(".table-scroll");
    if (!pane || !sc) return;
    pane.classList.toggle("has-scroll-right", sc.scrollWidth - sc.clientWidth - sc.scrollLeft > 4);
  }

  function exportCompareMarkdown() {
    const papers = getSelectedPapers();
    const clean = (s) => String(s || "").replace(/\|/g, "\\|").replace(/\n/g, " ");
    const lines = [
      "# 多篇论文横向对比表",
      "",
      "| 编号 | 论文 | 年份/出处 | 要解决的痛点 | 核心方法 | 数据集与关键指标 | 主要局限 |",
      "| :---: | :--- | :--- | :--- | :--- | :--- | :--- |",
      ...papers.map((p, i) => `| [${i + 1}] | ${clean(p.title_zh || p.title)} | ${clean(p.year)} ${clean(p.venue)} | ${clean(p.problem)} | ${clean(p.method)} | ${clean(p.metrics)} | ${clean((p.limitations || []).join("；"))} |`),
    ];
    downloadBlob(lines.join("\n"), "papers-comparison.md", "text/markdown;charset=utf-8");
    showToast("已导出 Markdown 对比表");
  }

  function exportCompareCsv() {
    const papers = getSelectedPapers();
    const cell = (s) => `"${String(s || "").replace(/"/g, '""')}"`;
    const rows = [
      ["编号", "中文标题", "英文标题", "年份", "期刊/会议", "痛点", "核心方法", "数据集", "关键指标", "主要局限"].map(cell).join(","),
      ...papers.map((p, i) => [
        `[${i + 1}]`, p.title_zh || p.title, p.title, p.year || "", p.venue || "",
        p.problem || "", p.method || "", p.datasets || "", p.metrics || "", (p.limitations || []).join("；"),
      ].map(cell).join(",")),
    ];
    downloadBlob("\uFEFF" + rows.join("\n"), "papers-comparison.csv", "text/csv;charset=utf-8");
    showToast("已导出 Excel 兼容 CSV");
  }

  async function runQA(qOverride = null) {
    const input = $("#qa-input");
    if (qOverride !== null) input.value = qOverride;
    const question = input.value.trim();
    if (!question) return;

    const btn = $("#btn-run-qa");
    btn.disabled = true;
    btn.textContent = "查证中...";
    try {
      const resp = await fetch("/api/qa", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question,
          paper_ids: getSelectedPapers().map((p) => p.id),
        }),
      });
      const res = await resp.json();
      if (!res.ok) {
        showToast(res.error || "问答失败");
        return;
      }
      $("#qa-result-grid").classList.remove("hidden");
      const qaMeta = $("#qa-meta");
      if (qaMeta) qaMeta.textContent = "";
      const badge = $("#qa-cite-badge");
      badge.classList.remove("hidden");
      badge.className = `verdict-badge ${res.citation_check.passed ? "ok" : "bad"}`;
      badge.textContent = res.citation_check.passed
        ? `✓ ${res.citation_check.valid_citations.length} 篇引用核验通过`
        : "⚠ 请核对引用";
      badge.title = res.citation_check.note;

      const ansBody = $("#qa-answer-body");
      ansBody.innerHTML = renderSimpleMarkdown(res.answer_md, true);
      ansBody.onclick = (e) => {
        const chip = e.target.closest(".cite-chip");
        if (!chip) return;
        const cNum = chip.dataset.cite;
        $$(".ev-card").forEach((c) => c.classList.remove("highlight"));
        const target = $(`.ev-card[data-cite="${cNum}"]`);
        if (target) {
          target.classList.add("highlight");
          target.scrollIntoView({ behavior: "smooth", block: "nearest" });
        }
      };

      $("#qa-evidence-list").innerHTML = (res.evidence || [])
        .map(
          (ev) => `
        <div class="ev-card" data-cite="${ev.cite}">
          <div class="ev-head">
            <span><strong style="color:#1e4388;">[${ev.cite}]</strong> ${esc(ev.section)} · ${esc(ev.year)}</span>
            <span class="mono">相关度 ${Math.round(ev.relevance_pct)}%</span>
          </div>
          <div style="font-weight:600;color:#18181b;font-size:11.6px;margin-bottom:3px;">${esc(ev.title_zh)}</div>
          <div style="color:#52525b;">${esc(ev.text)}</div>
        </div>`
        )
        .join("");
    } finally {
      btn.disabled = false;
      btn.textContent = "提问并查证";
    }
  }

  // ==================== VIEW 3: IDEAS & RELATED WORK STUDIO ====================
  function switchStudioMode(mode) {
    state.studioMode = mode;
    $$("#studio-switcher .seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.studio === mode));
    $$(".studio-pane").forEach((p) => p.classList.toggle("active", p.id === `studio-${mode}`));
    onEnterStudio();
  }

  function onEnterStudio() {
    const key = selectionKey();
    if (state.studioMode === "ideas" && state.ideasKey !== key) {
      runIdeaMining();
    } else if (state.studioMode === "review" && state.reviewKey !== key) {
      runRelatedWork();
    }
  }

  function dotsBar(n) {
    const v = Math.max(1, Math.min(5, Number(n) || 3));
    return "●".repeat(v) + "○".repeat(5 - v);
  }

  async function runIdeaMining() {
    const btn = $("#btn-mine-ideas");
    btn.disabled = true;
    btn.textContent = "挖掘中...";
    try {
      const resp = await fetch("/api/ideas", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          paper_ids: getSelectedPapers().map((p) => p.id),
          user_focus: $("#idea-focus-input").value.trim(),
        }),
      });
      const res = await resp.json();
      if (!res.ok) {
        showToast(res.error || "分析失败");
        return;
      }
      state.ideasData = res;
      state.ideasKey = selectionKey();
      const ideaTag = $("#idea-engine-tag");
      if (ideaTag) ideaTag.textContent = "";

      // Timeline
      $("#idea-timeline").innerHTML = (res.timeline || [])
        .map(
          (t) => `
        <div class="tl-card">
          <div class="tl-year"><span>${esc(t.year)}</span><span class="cite-chip">[${t.cite}]</span></div>
          <div class="tl-title">${esc(t.title_zh)}</div>
          <div class="tl-good"><strong>✓ 突破：</strong>${esc(t.breakthrough)}</div>
          <div class="tl-gap"><strong>! 遗留：</strong>${esc(t.remaining_issue)}</div>
        </div>`
        )
        .join("");

      // Gaps
      $("#idea-gaps").innerHTML = (res.gaps || [])
        .map((g, i) => {
          const isHigh = String(g.severity || "").includes("高");
          const evs = (g.evidence || [])
            .map((e) => `<div><span class="cite-chip">[${e.cite}]</span> ${esc(e.quote)}</div>`)
            .join("");
          return `
          <div class="gap-card">
            <div class="gap-top">
              <span class="gap-title">空白 ${i + 1} · ${esc(g.title)}</span>
              <span class="sev-pill ${isHigh ? "" : "med"}">${esc(g.severity || "中")}优先级</span>
            </div>
            <div class="gap-desc">${esc(g.description)}</div>
            <div class="gap-ev">${evs}</div>
          </div>`;
        })
        .join("");

      // Innovation Ideas
      $("#idea-cards").innerHTML = (res.ideas || [])
        .map((id, i) => {
          const sc = id.scores || {};
          const cites = (id.inspired_by || []).map((c) => `<span class="cite-chip">[${c}]</span>`).join("");
          return `
          <div class="idea-card">
            <div class="idea-head">
              <div style="flex:1;min-width:260px;">
                <span class="idea-num">PROPOSAL 0${i + 1} · 启发自 ${cites || "当前论文库"}</span>
                <h4 class="idea-title">${esc(id.title)}</h4>
                <p class="idea-tagline">${esc(id.tagline || "")}</p>
              </div>
              <div class="idea-scores">
                <div class="score-col"><div>新颖度</div><div class="score-dots">${dotsBar(sc.novelty)}</div></div>
                <div class="score-col"><div>可行性</div><div class="score-dots">${dotsBar(sc.feasibility)}</div></div>
                <div class="score-col"><div>单卡友好</div><div class="score-dots">${dotsBar(sc.compute_friendly)}</div></div>
              </div>
            </div>
            <div class="idea-grid">
              <div class="rc-box">
                <div class="rc-box-label">核心假设（为什么预期有效？）</div>
                <p>${esc(id.hypothesis || "")}</p>
              </div>
              <div class="rc-box">
                <div class="rc-box-label">具体技术路线</div>
                <p>${esc(id.method_sketch || "")}</p>
              </div>
            </div>
            <div class="idea-exp-grid">
              <div><strong>建议对比基线 (Baselines)：</strong><br/>${(id.baselines || []).map((x) => `• ${esc(x)}`).join("<br/>")}</div>
              <div><strong>消融实验清单 (Ablations)：</strong><br/>${(id.ablations || []).map((x) => `• ${esc(x)}`).join("<br/>")}</div>
              <div><strong>推荐评测指标：</strong><br/>${esc(id.metrics || "")}</div>
            </div>
            ${id.risk ? `<div class="idea-risk"><strong>⚠ 潜在风险与规避：</strong>${esc(id.risk)}</div>` : ""}
          </div>`;
        })
        .join("");
    } finally {
      btn.disabled = false;
      btn.textContent = "挖掘空白与创新点";
    }
  }

  function exportIdeasMarkdown() {
    const d = state.ideasData;
    if (!d) return;
    const lines = [
      "# 开题研究空白与创新点提案",
      "",
      `> 生成方式：${d.engine_used} ｜ 关注方向：${d.user_focus || "通用"}`,
      "",
      "## 一、共性研究空白 (Research Gaps)",
      ...(d.gaps || []).map((g, i) => `### ${i + 1}. ${g.title}（${g.severity}优先级）\n${g.description}\n`),
      "## 二、备选创新点与实验设计",
      ...(d.ideas || []).map((id, i) =>
        [
          `### 方案 ${i + 1}：${id.title}`,
          `- **核心卖点**：${id.tagline}`,
          `- **科学假设**：${id.hypothesis}`,
          `- **技术路线**：${id.method_sketch}`,
          `- **对比基线**：${(id.baselines || []).join(" / ")}`,
          `- **消融实验**：${(id.ablations || []).join(" / ")}`,
          `- **评测指标**：${id.metrics}`,
          `- **风险提示**：${id.risk || ""}`,
          "",
        ].join("\n")
      ),
      "## 三、参考论文",
      ...(d.references || []).map((r) => `- **[${r.cite}]** ${r.title} (${r.year}, ${r.venue})`),
    ];
    downloadBlob(lines.join("\n"), "research-idea-proposal.md", "text/markdown;charset=utf-8");
    showToast("已导出开题提案 Markdown");
  }

  async function runRelatedWork() {
    const btn = $("#btn-gen-review");
    btn.disabled = true;
    btn.textContent = "撰写中...";
    try {
      const resp = await fetch("/api/review", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          paper_ids: getSelectedPapers().map((p) => p.id),
          language: $("#rev-lang").value,
          style: $("#rev-style").value,
          topic_hint: $("#rev-topic").value.trim(),
        }),
      });
      const res = await resp.json();
      if (!res.ok) {
        showToast(res.error || "生成失败");
        return;
      }
      state.reviewData = res;
      state.reviewKey = selectionKey();
      const revMeta = $("#rev-meta");
      if (revMeta) revMeta.textContent = "";
      $("#rev-draft-body").innerHTML = renderSimpleMarkdown(res.draft_md, false);
      $("#rev-bib-box").textContent = res.bibtex || "";
    } finally {
      btn.disabled = false;
      btn.textContent = "生成综述 & BibTeX";
    }
  }

  // ==================== VIEW 4: KNOWLEDGE GRAPH & LANGGRAPH EXPERT TOOL ====================
  function setKgDrawerOpen(open) {
    state.kgDrawerOpen = Boolean(open);
    const drawer = $("#kg-drawer");
    const trigger = $("#kg-drawer-toggle");
    if (drawer) {
      drawer.classList.toggle("open", state.kgDrawerOpen);
      drawer.setAttribute("aria-hidden", state.kgDrawerOpen ? "false" : "true");
    }
    if (trigger) {
      trigger.classList.toggle("active", state.kgDrawerOpen);
      trigger.setAttribute("aria-expanded", state.kgDrawerOpen ? "true" : "false");
    }
  }

  function setKgChainMenuOpen(open) {
    const pop = $("#multihop-box");
    const btn = $("#kg-chain-btn");
    if (!pop || !btn) return;
    pop.classList.toggle("hidden", !open);
    btn.classList.toggle("active", Boolean(open) || Boolean(state.selectedPathEdgeIds?.length));
    btn.setAttribute("aria-expanded", open ? "true" : "false");
  }

  function getConceptInfo(rawName) {
    const key = String(rawName || "").trim();
    const entry = state.kgPayload?.concepts?.[key];
    if (entry) {
      const zh = String(entry.zh || key).trim();
      const en = String(entry.en || key).trim();
      const hasZh = Boolean(entry.has_zh) && zh.toLowerCase() !== en.toLowerCase();
      return {
        en,
        zh,
        hasZh,
        desc: String(entry.desc || "").trim(),
        docIndices: entry.doc_indices || [],
        paperIds: entry.paper_ids || [],
        source: entry.source || "",
        year: entry.year || "",
      };
    }
    const tHit = (state.kgPayload?.triples || []).find((t) => t.head === key || t.tail === key);
    const fallbackZh = tHit ? (tHit.head === key ? tHit.head_zh : tHit.tail_zh) || key : key;
    return {
      en: key,
      zh: fallbackZh,
      hasZh: fallbackZh.toLowerCase() !== key.toLowerCase(),
      desc: "",
      docIndices: tHit?.doc_indices || [],
      paperIds: tHit?.paper_ids || [],
      source: tHit?.source || "",
      year: "",
    };
  }

  function formatConceptInline(rawName, lang = state.graphLang) {
    const info = getConceptInfo(rawName);
    if (lang === "en") return info.en;
    if (lang === "zh") return info.hasZh ? info.zh : info.en;
    if (!info.hasZh) return info.en;
    // Compact inline label for acronyms vs full English phrases
    return /^[A-Za-z0-9\-+/.]{2,12}$/.test(info.en) ? `${info.zh} (${info.en})` : info.zh;
  }

  function formatRelLabel(code, lang = state.graphLang) {
    const rm = relMeta(code);
    return lang === "en" ? code : rm.zh || code;
  }

  function jumpToPaperFromGraph(paperId, docIdx = null) {
    let target = paperId ? state.papers.find((p) => p.id === paperId) : null;
    if (!target && docIdx !== null && state.kgPayload?.docs?.[docIdx]) {
      const d = state.kgPayload.docs[docIdx];
      target = state.papers.find((p) => p.id === d.paper_id || (d.doc_id && p.arxiv_id === d.doc_id) || (d.title_zh && p.title_zh === d.title_zh));
    }
    if (!target) {
      showToast("未在当前论文库中找到对应文献");
      return;
    }
    state.activePaperId = target.id;
    state.paperDetailMode = "card";
    setKgDrawerOpen(false);
    renderLibraryList();
    renderReadingCard();
    switchView("library");
  }

  function askAgentAboutGraphTopic(prompt, paperId = null, multiPaper = false) {
    if (paperId) {
      const found = state.papers.find((p) => p.id === paperId);
      if (found) {
        state.activePaperId = found.id;
        renderLibraryList();
      }
    }
    setKgDrawerOpen(false);
    setKgChainMenuOpen(false);
    state.rightOpen = true;
    if (window.innerWidth >= 1180) state.rightUserOverride = true;
    updateShellLayout();
    sendAgentChat(prompt, multiPaper || !paperId ? "selected" : "current");
  }

  function clearKgSelection() {
    state.selectedTripleId = null;
    state.selectedNode = null;
    state.selectedPathEdgeIds = null;
    updateKgChainBadge();
    renderFocusCard();
    renderTripleCards();
    applyGraphHighlight();
  }

  function updateKgChainBadge() {
    const clearBtn = $("#kg-chain-clear");
    const btn = $("#kg-chain-btn");
    const hasActive = Boolean(state.selectedPathEdgeIds?.length);
    clearBtn?.classList.toggle("hidden", !hasActive);
    const popOpen = $("#multihop-box") && !$("#multihop-box").classList.contains("hidden");
    btn?.classList.toggle("active", hasActive || popOpen);
    $$("#multihop-box .kg-chain-item").forEach((el) => {
      el.classList.toggle("active", hasActive && el.dataset.eids === state.selectedPathEdgeIds.join(","));
    });
  }

  function renderMultiHopMenu() {
    const wrap = $("#kg-chain-wrap");
    const pop = $("#multihop-box");
    const cnt = $("#kg-chain-cnt");
    if (!wrap || !pop) return;
    const visibleIds = new Set(getFilteredTriples().map((t) => t.id));
    const paths = (state.kgPayload?.summary?.multi_hop_paths || []).filter((p) => (p.edges || []).every((e) => visibleIds.has(e.id)));
    if (!paths.length) {
      wrap.classList.add("hidden");
      setKgChainMenuOpen(false);
      return;
    }
    wrap.classList.remove("hidden");
    if (cnt) cnt.textContent = `${paths.length} 条`;
    pop.innerHTML = paths
      .map((p, pi) => {
        const eids = p.edges.map((x) => x.id).join(",");
        const active = state.selectedPathEdgeIds?.join(",") === eids;
        const segs = p.nodes
          .map((n, i) => {
            const label = `<span class="kg-cn-node">${esc(formatConceptInline(n))}</span>`;
            if (i >= p.edges.length) return label;
            const rm = relMeta(p.edges[i].relation);
            const rTxt = formatRelLabel(p.edges[i].relation);
            return `${label}<span class="kg-cn-rel" style="color:${rm.color || p.edges[i].color};background:${rm.bg || "#f1f5f9"};">${esc(rTxt)} →</span>`;
          })
          .join("");
        return `<button class="kg-chain-item ${active ? "active" : ""}" data-pi="${pi}" data-eids="${esc(eids)}" type="button">${segs}</button>`;
      })
      .join("");
    pop.onclick = (e) => {
      const row = e.target.closest(".kg-chain-item");
      if (!row) return;
      const ids = paths[Number(row.dataset.pi)].edges.map((x) => x.id);
      const same = state.selectedPathEdgeIds?.join(",") === ids.join(",");
      state.selectedPathEdgeIds = same ? null : ids;
      state.selectedTripleId = null;
      state.selectedNode = null;
      setKgChainMenuOpen(false);
      updateKgChainBadge();
      renderTripleCards();
      renderFocusCard();
      applyGraphHighlight();
    };
    updateKgChainBadge();
  }

  function switchGraphMode(mode) {
    const safeMode = mode === "single" ? "single" : "library";
    state.graphMode = safeMode;
    $$("#graph-mode-switcher .seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.gmode === safeMode));
    $("#scierc-controls")?.classList.add("hidden");
    $("#kg-workspace-pane").classList.toggle("hidden", safeMode === "single");
    $("#single-extract-pane").classList.toggle("hidden", safeMode !== "single");
    hideTooltip();
    state.hoveredNode = null;
    const meta = $("#graph-stats-sub");
    if (safeMode === "single" && meta) {
      meta.textContent = "粘贴单句学术文本，抽取并核对 7 类逻辑关系";
    }
    onEnterGraph();
  }

  async function onEnterGraph() {
    if (state.graphMode !== "single") {
      const resp = await fetch("/api/papers/graph", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ paper_ids: getSelectedPapers().map((p) => p.id) }),
      });
      const data = await resp.json();
      state.kgPayload = data;
      state.activeRelFilter = "ALL";
      state.selectedTripleId = null;
      state.selectedNode = null;
      state.selectedPathEdgeIds = null;
      setKgChainMenuOpen(false);
      renderKgInspector(data);
      requestAnimationFrame(() => {
        buildAndRenderGraph();
      });
    } else if (!state.singleInited) {
      state.singleInited = true;
      renderSuggestChips();
      updateLivePreview();
      runExtract(false);
    }
  }

  async function runSciErcAgent() {
    const btn = $("#btn-run-agent");
    btn.disabled = true;
    btn.textContent = "运行中...";
    ["retrieve", "extract", "verify", "report"].forEach((id) => {
      const el = $(`#pipe-${id}`);
      el.classList.remove("done", "retried");
      el.classList.add("running");
      $(`#ms-${id}`).textContent = "...";
    });
    try {
      const resp = await fetch("/api/agent", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query: $("#query-input").value.trim(),
          top_k: Number($("#topk-select").value || 5),
          corpus_key: $("#corpus-select").value || undefined,
          simulate_retry: $("#sim-retry-toggle").checked,
        }),
      });
      const data = await resp.json();
      data.source_mode = "scierc";
      state.kgPayload = data;
      state.activeRelFilter = "ALL";
      state.selectedTripleId = null;
      state.selectedNode = null;
      state.selectedPathEdgeIds = null;

      const t = data.node_timings || {};
      const byNode = {};
      (data.trajectory || []).forEach((s) => (byNode[s.node] = s));
      ["retrieve", "extract", "verify", "report"].forEach((id) => {
        const el = $(`#pipe-${id}`);
        el.classList.remove("running", "done", "retried");
        el.classList.add(data.retry_triggered && (id === "extract" || id === "verify") ? "retried" : "done");
        $(`#ms-${id}`).textContent = t[id] !== undefined ? `${t[id]} ms` : "--";
        $(`#desc-${id}`).textContent = byNode[id]?.detail || "完成";
      });
      const arc = $("#retry-arc-badge");
      arc.classList.toggle("triggered", Boolean(data.retry_triggered));
      $("#retry-arc-text").textContent = data.retry_triggered
        ? `已触发自动改错 · 拦下并修复 ${data.summary.recovered_count} 条出错句子`
        : "自动返工机制：首检全过，无需返工";

      renderKgInspector(data);
      buildAndRenderGraph();
    } finally {
      btn.disabled = false;
      btn.textContent = "运行 LangGraph 自检";
    }
  }

  function renderKgInspector(data) {
    const triples = data.triples || [];
    const docs = data.docs || [];
    const traj = data.trajectory || [];

    $("#cnt-triples").textContent = String(triples.length);
    $("#cnt-docs").textContent = String(docs.length);
    $("#cnt-audit").textContent = String(traj.length || docs.length);
    const dCnt = $("#kg-drawer-cnt");
    if (dCnt) dCnt.textContent = String(triples.length);

    const callout = $("#retry-callout");
    if (callout) {
      if (data.retry_triggered && data.retry_history?.length) {
        callout.classList.remove("hidden");
        callout.innerHTML = `<span><strong>自动改错已生效：</strong>拦下并修复 ${data.retry_history.length} 条异常。</span><button class="icon-btn" id="jump-audit-btn" type="button">看 Diff →</button>`;
        $("#jump-audit-btn").onclick = () => switchKgSubtab("audit");
      } else {
        callout.classList.add("hidden");
      }
    }

    renderRelFilterBar(getScopedGraphContext().triples);
    renderMultiHopMenu();
    renderTripleCards();
    renderFocusCard();

    const docsBox = $("#docs-list");
    docsBox.innerHTML = docs
      .map((d) => {
        const title = d.title_zh || d.doc_id || "";
        const snip = String(d.clean || "").replace(`${title} — `, "").trim();
        const venueYr = formatVenueYear(d.venue || d.source, d.year);
        return `
        <div class="kg-doc-row" id="kg-doc-${d.index}">
          <div class="kg-doc-top">
            <span class="mono"><strong style="color:#1e4388;">[${d.index + 1}]</strong> ${esc(venueYr || d.source || "")}</span>
            ${d.paper_id ? `<button class="kg-doc-jump" data-jump-pid="${esc(d.paper_id)}" data-jump-idx="${d.index}" type="button">去精读 →</button>` : ""}
          </div>
          <div class="kg-doc-title">${esc(title)}</div>
          <div class="kg-doc-snip">${highlightSentenceHtml(snip, d.head_span, d.tail_span)}</div>
        </div>`;
      })
      .join("");
    docsBox.onclick = (e) => {
      const btn = e.target.closest("[data-jump-pid]");
      if (!btn) return;
      jumpToPaperFromGraph(btn.dataset.jumpPid, Number(btn.dataset.jumpIdx));
    };

    // Audit tab
    const diffBox = $("#retry-diff-box");
    if (data.retry_history?.length) {
      diffBox.innerHTML = data.retry_history
        .map(
          (h) => `
        <div class="diff-card">
          <div class="diff-title">自动改错记录 · [${h.doc_index + 1}] ${esc(h.doc_id)}（第 ${h.round_from} → ${h.round_to} 轮）</div>
          <div class="diff-pre bad">${esc(h.before_raw)}</div>
          <div style="color:#b91c1c;margin:3px 0 5px;">错因：${esc((h.before_issues || []).join("；"))}</div>
          <div class="diff-pre good">${esc(h.after_raw)}</div>
        </div>`
        )
        .join("");
    } else {
      diffBox.innerHTML = "";
    }

    $("#traj-timeline").innerHTML = traj.length
      ? traj.map((s) => `<li class="traj-item ${esc(s.status)}"><div class="traj-top"><span>${esc(s.title)}</span><span class="mono muted-text">${esc(s.ms)} ms</span></div><div class="traj-detail">${esc(s.detail)}</div></li>`).join("")
      : `<li class="traj-item ok"><div class="traj-top"><span>论文图谱自动校验</span><span class="mono muted-text">已完成</span></div><div class="traj-detail">已汇总当前已选论文的概念关系与出处核对记录。</div></li>`;

    $("#audit-list").innerHTML = docs
      .map((d) => {
        const checks = d.audit?.checks || {};
        const keys = ["json_schema", "relation_enum", "entity_grounding"].filter((k) => checks[k]);
        if (!keys.length) return "";
        const isReview = d.audit?.status === "review";
        const badgeCls = isReview ? "gate-warn" : d.audit.passed ? "gate-ok" : "gate-bad";
        const badgeText = isReview ? "! 待复核" : d.audit.passed ? "✓ 通过" : "✕ 拦截";
        return `<div class="audit-doc-card"><div class="audit-doc-head"><span class="mono">[${d.index + 1}] ${esc(d.doc_id)}</span><span class="${badgeCls}">${badgeText}</span></div>${keys
          .map((k) => {
            const c = checks[k];
            const cls = c.warn ? "gate-warn" : c.ok ? "gate-ok" : "gate-bad";
            const mark = c.warn ? "!" : c.ok ? "✓" : "✕";
            return `<div class="gate-line"><span class="${cls}">${mark}</span><span><strong>${esc(c.label)}：</strong>${esc(c.detail)}</span></div>`;
          })
          .join("")}</div>`;
      })
      .join("");
  }

  function switchKgSubtab(name) {
    $$("#kg-workspace-pane .subtab").forEach((b) => b.classList.toggle("active", b.dataset.subtab === name));
    $$("#kg-workspace-pane .subview").forEach((v) => v.classList.toggle("active", v.id === `subview-${name}`));
  }

  function getScopedGraphContext() {
    const all = state.kgPayload?.triples || [];
    const docs = state.kgPayload?.docs || [];
    const focusBtn = $("#kg-scope-focus");
    const cur = getActivePaper();
    const curLabel = getPaperDisplayLabel(cur, 14);
    if (focusBtn) {
      focusBtn.title = cur ? `仅显示「${curLabel}」及其 1 跳直接关联概念` : "仅显示当前阅读论文及其关联概念";
    }
    if (state.graphScope !== "focus" || state.graphMode === "single" || !docs.length) {
      return { triples: all, seedNodes: null, focusLabel: "" };
    }
    const curKey = cur?.arxiv_id || cur?.id || "";
    let doc = docs.find((d) => curKey && d.doc_id === curKey) || docs.find((d) => cur?.title_zh && d.title_zh === cur.title_zh) || docs[0];
    const seedNodes = new Set();
    for (const t of all) {
      if ((t.doc_indices || []).includes(doc.index)) {
        seedNodes.add(t.head);
        seedNodes.add(t.tail);
      }
    }
    const scoped = all.filter((t) => seedNodes.has(t.head) || seedNodes.has(t.tail));
    const focusLabel = getPaperDisplayLabel(cur && doc.doc_id === curKey ? cur : { title_zh: doc.title_zh, title: doc.doc_id }, 16);
    return { triples: scoped, seedNodes, focusLabel };
  }

  function getFilteredTriples() {
    const { triples } = getScopedGraphContext();
    return state.activeRelFilter === "ALL" ? triples : triples.filter((t) => t.relation === state.activeRelFilter);
  }

  function renderRelFilterBar(triples) {
    const counts = {};
    triples.forEach((t) => (counts[t.relation] = (counts[t.relation] || 0) + 1));
    const keys = Object.keys(counts);
    const bar = $("#rel-filter-bar");
    if (!bar) return;
    if (!keys.length) {
      bar.innerHTML = "";
      return;
    }
    const allLabel = state.graphLang === "en" ? "All" : "全部";
    bar.innerHTML = [
      `<button class="kg-df-btn ${state.activeRelFilter === "ALL" ? "active" : ""}" data-rel="ALL" type="button">${allLabel}<span class="kg-df-cnt">${triples.length}</span></button>`,
      ...keys.map((code) => {
        const m = relMeta(code);
        const active = state.activeRelFilter === code;
        const label = formatRelLabel(code);
        return `<button class="kg-df-btn ${active ? "active" : ""}" data-rel="${esc(code)}" type="button"><span class="kg-df-dot" style="background:${m.color || "#64748b"}"></span><span>${esc(label)}</span><span class="kg-df-cnt">${counts[code]}</span></button>`;
      }),
    ].join("");
    bar.onclick = (e) => {
      const btn = e.target.closest(".kg-df-btn");
      if (!btn) return;
      state.activeRelFilter = btn.dataset.rel;
      state.selectedTripleId = null;
      state.selectedNode = null;
      state.selectedPathEdgeIds = null;
      renderRelFilterBar(getScopedGraphContext().triples);
      renderMultiHopMenu();
      renderTripleCards();
      renderFocusCard();
      buildAndRenderGraph();
    };
  }

  function renderTripleCards() {
    const list = $("#triple-list");
    if (!list) return;
    const triples = getFilteredTriples();
    const dCnt = $("#kg-drawer-cnt");
    if (dCnt) dCnt.textContent = String(triples.length);
    $("#cnt-triples").textContent = String(triples.length);
    if (!triples.length) {
      list.innerHTML = `<div class="muted-text" style="padding:24px 8px;text-align:center;font-size:12.5px;">当前筛选下暂无关系记录</div>`;
      return;
    }
    list.innerHTML = triples
      .map((t) => {
        const rm = relMeta(t.relation);
        const hInfo = getConceptInfo(t.head);
        const tInfo = getConceptInfo(t.tail);
        const hMain = state.graphLang === "en" ? hInfo.en : hInfo.zh;
        const tMain = state.graphLang === "en" ? tInfo.en : tInfo.zh;
        const verb = formatRelLabel(t.relation);
        const showEnSub = state.graphLang !== "en" && (hInfo.hasZh || tInfo.hasZh);
        const firstIdx = (t.doc_indices || [])[0];
        const doc = firstIdx !== undefined ? state.kgPayload?.docs?.[firstIdx] : null;
        const venueYr = doc ? formatVenueYear(doc.venue || doc.source, doc.year) : "";
        const cites = (t.doc_indices || []).map((i) => `[${i + 1}]`).join(" ");
        return `
        <div class="kg-rel-item ${state.selectedTripleId === t.id ? "selected" : ""}" data-tid="${esc(t.id)}">
          <div class="kg-ri-main">
            <span>${esc(hMain)}</span>
            <span class="kg-ri-verb" style="background:${rm.bg || "#f1f5f9"};color:${rm.color || "#334155"};">${esc(verb)}</span>
            <span>${esc(tMain)}</span>
          </div>
          ${showEnSub ? `<div class="kg-ri-sub">${esc(hInfo.en)} → ${esc(tInfo.en)}</div>` : ""}
          <div class="kg-ri-foot">
            <span class="mono">${esc(cites)}${venueYr ? ` · ${esc(venueYr)}` : ""}</span>
            <span>${t.recovered_by_retry ? `<span class="retry-fixed-tag">自动改错</span> ` : ""}<span class="pass-tag">✓ 已核对</span></span>
          </div>
        </div>`;
      })
      .join("");
    list.onclick = (e) => {
      const card = e.target.closest(".kg-rel-item");
      if (!card) return;
      selectTriple(state.selectedTripleId === card.dataset.tid ? null : card.dataset.tid);
    };
  }

  function renderFocusCard() {
    const dock = $("#evidence-dock");
    if (!dock) return;
    if (!state.kgPayload || (!state.selectedNode && !state.selectedTripleId)) {
      dock.classList.add("hidden");
      dock.innerHTML = "";
      $("#kg-legend")?.classList.remove("hidden");
      return;
    }
    $("#kg-legend")?.classList.add("hidden");

    const triples = getFilteredTriples();
    if (state.selectedNode) {
      const nid = state.selectedNode;
      const info = getConceptInfo(nid);
      const hits = triples.filter((t) => t.head === nid || t.tail === nid);
      const docIndices = info.docIndices.length ? info.docIndices : Array.from(new Set(hits.flatMap((h) => h.doc_indices || [])));
      const primaryIdx = docIndices[0];
      const primaryDoc = primaryIdx !== undefined ? state.kgPayload.docs?.[primaryIdx] : null;
      const primaryPid = primaryDoc?.paper_id || info.paperIds?.[0] || null;
      const citeNums = docIndices.map((i) => `[${i + 1}]`).join(" ");
      const venueYr = primaryDoc ? formatVenueYear(primaryDoc.venue || primaryDoc.source, primaryDoc.year) : info.source;
      const mainTitle = info.hasZh ? info.zh : info.en;
      const subLine = info.hasZh ? `${info.en} · 关联 ${hits.length} 条关系` : `关联 ${hits.length} 条关系`;
      const fallbackSnip = primaryDoc ? String(primaryDoc.clean || "").replace(`${primaryDoc.title_zh || ""} — `, "").trim() : "";
      const descText = info.desc || fallbackSnip;

      const relRowsHtml = hits
        .slice(0, 5)
        .map((tr) => {
          const isOut = tr.head === nid;
          const other = isOut ? tr.tail : tr.head;
          const rm = relMeta(tr.relation);
          const vTxt = `${formatRelLabel(tr.relation)}${isOut ? " →" : " ←"}`;
          return `<button class="kg-fc-rel-row" data-jump-node="${esc(other)}" type="button">
            <span class="kg-fc-rel-tag" style="background:${rm.bg || "#f1f5f9"};color:${rm.color || "#334155"};">${esc(vTxt)}</span>
            <span class="kg-fc-rel-target">${esc(formatConceptInline(other))}</span>
          </button>`;
        })
        .join("");

      dock.innerHTML = `
        <div class="kg-fc-top">
          <span class="kg-fc-cite mono">${citeNums ? `出处 ${esc(citeNums)}` : "概念速查"}${venueYr ? ` · ${esc(venueYr)}` : ""}</span>
          <button class="kg-fc-close" id="kg-fc-close" type="button" aria-label="关闭概念卡">×</button>
        </div>
        <div class="kg-fc-title">${esc(mainTitle)}</div>
        <div class="kg-fc-sub mono">${esc(subLine)}</div>
        ${descText ? `<p class="kg-fc-desc">${esc(descText)}</p>` : ""}
        ${relRowsHtml ? `<div class="kg-fc-rels">${relRowsHtml}</div>` : ""}
        <div class="kg-fc-actions">
          ${primaryDoc ? `<button class="btn btn-secondary" id="kg-fc-locate" type="button">定位原文 [${primaryIdx + 1}]</button>` : ""}
          <button class="btn btn-primary" id="kg-fc-ask" type="button">问 AI 讲透它</button>
        </div>`;
      dock.classList.remove("hidden");

      $("#kg-fc-close").onclick = clearKgSelection;
      const locBtn = $("#kg-fc-locate");
      if (locBtn) locBtn.onclick = () => jumpToPaperFromGraph(primaryPid, primaryIdx);
      $("#kg-fc-ask").onclick = () => {
        const termStr = info.hasZh ? `「${info.zh}（${info.en}）」` : `「${info.en}」`;
        const relHint = hits
          .slice(0, 3)
          .map((tr) => `${formatConceptInline(tr.head)} ${formatRelLabel(tr.relation)} ${formatConceptInline(tr.tail)}`)
          .join("；");
        const prompt = relHint
          ? `请结合当前文献，用通俗易懂的语言讲透 ${termStr} 是什么、解决什么问题，并说明它在这些关系中的作用与区别：${relHint}。`
          : `请结合当前文献，用通俗易懂的语言讲透 ${termStr} 是什么、核心原理以及有什么优缺点。`;
        askAgentAboutGraphTopic(prompt, primaryPid, docIndices.length > 1);
      };
      dock.querySelectorAll("[data-jump-node]").forEach((btn) => {
        btn.onclick = () => selectNode(btn.dataset.jumpNode);
      });
      return;
    }

    const tr = triples.find((x) => x.id === state.selectedTripleId);
    if (!tr) {
      dock.classList.add("hidden");
      return;
    }
    const rm = relMeta(tr.relation);
    const hInfo = getConceptInfo(tr.head);
    const tInfo = getConceptInfo(tr.tail);
    const docIdx = tr.doc_indices?.[0];
    const doc = docIdx !== undefined ? state.kgPayload.docs?.[docIdx] : null;
    const pid = doc?.paper_id || tr.paper_ids?.[0] || null;
    const venueYr = doc ? formatVenueYear(doc.venue || doc.source, doc.year) : tr.source;
    const snip = doc ? String(doc.clean || "").replace(`${doc.title_zh || ""} — `, "").trim() : "";
    const hasBi = hInfo.hasZh || tInfo.hasZh;

    dock.innerHTML = `
      <div class="kg-fc-top">
        <span class="kg-fc-cite mono">${doc ? `出处 [${docIdx + 1}]` : "关系核对"}${venueYr ? ` · ${esc(venueYr)}` : ""}</span>
        <button class="kg-fc-close" id="kg-fc-close" type="button" aria-label="关闭关系卡">×</button>
      </div>
      <div class="kg-fc-title" style="display:flex;align-items:center;flex-wrap:wrap;gap:6px;font-size:14px;">
        <span>${esc(hInfo.zh)}</span>
        <span class="kg-ri-verb" style="background:${rm.bg || "#f1f5f9"};color:${rm.color || "#334155"};">${esc(rm.zh || tr.relation)}</span>
        <span>${esc(tInfo.zh)}</span>
      </div>
      ${hasBi ? `<div class="kg-fc-sub mono">${esc(hInfo.en)} —${esc(tr.relation)}→ ${esc(tInfo.en)}</div>` : ""}
      ${snip ? `<p class="kg-fc-desc">${highlightSentenceHtml(snip, doc?.head_span, doc?.tail_span)}</p>` : ""}
      <div class="kg-fc-actions">
        ${doc ? `<button class="btn btn-secondary" id="kg-fc-locate" type="button">定位原文 [${docIdx + 1}]</button>` : ""}
        <button class="btn btn-primary" id="kg-fc-ask" type="button">问 AI 展开解释</button>
      </div>`;
    dock.classList.remove("hidden");
    $("#kg-fc-close").onclick = clearKgSelection;
    const locBtn = $("#kg-fc-locate");
    if (locBtn) locBtn.onclick = () => jumpToPaperFromGraph(pid, docIdx);
    $("#kg-fc-ask").onclick = () => {
      const prompt = `请结合原文详细解释「${formatConceptInline(tr.head, "bi")}」为何与「${formatConceptInline(tr.tail, "bi")}」构成「${rm.zh_full || rm.zh}」关系，并给出具体背景与优劣分析。`;
      askAgentAboutGraphTopic(prompt, pid, (tr.doc_indices || []).length > 1);
    };
  }

  function nudgeNodeClearOfFocusCard(nd) {
    if (!nd || !state.selectedNode) return;
    const { w, h } = state.kgSize;
    const sx = nd.x * state.kgTransform.scale + state.kgTransform.x;
    const sy = nd.y * state.kgTransform.scale + state.kgTransform.y;
    const cardW = Math.min(372, w * 0.42);
    const cardTop = h - 300;
    if (sx - (nd.w * state.kgTransform.scale) / 2 < cardW && sy + (nd.h * state.kgTransform.scale) / 2 > cardTop) {
      const needUp = Math.min(sy - 80, sy + (nd.h * state.kgTransform.scale) / 2 - cardTop + 26);
      if (needUp > 0) {
        state.kgTransform.y -= needUp;
        applyKgTransform();
      }
    }
  }

  function selectTriple(tid) {
    state.selectedTripleId = tid;
    state.selectedNode = null;
    state.selectedPathEdgeIds = null;
    updateKgChainBadge();
    renderTripleCards();
    renderFocusCard();
    applyGraphHighlight();
  }

  function selectNode(nid) {
    state.selectedNode = state.selectedNode === nid ? null : nid;
    state.selectedTripleId = null;
    state.selectedPathEdgeIds = null;
    updateKgChainBadge();
    renderTripleCards();
    renderFocusCard();
    applyGraphHighlight();
    if (state.selectedNode) {
      const nd = state.kgNodes.find((x) => x.id === state.selectedNode);
      nudgeNodeClearOfFocusCard(nd);
    }
  }

  // -------------------- G1 Tidy Clustered Interactive SVG Knowledge Graph --------------------
  const CLUSTER_THEMES = [
    { fill: "rgba(30, 67, 136, 0.032)", stroke: "#cdd8ea", label: "#476291", anchorFill: "#eef3fc", anchorStroke: "#1e4388", badgeBg: "#1e4388" },
    { fill: "rgba(15, 118, 110, 0.028)", stroke: "#cadbd9", label: "#3a6b66", anchorFill: "#eff7f6", anchorStroke: "#0f766e", badgeBg: "#0f766e" },
    { fill: "rgba(100, 116, 139, 0.03)", stroke: "#d2d9e4", label: "#526075", anchorFill: "#f4f6fa", anchorStroke: "#475569", badgeBg: "#475569" },
  ];

  function measureTextPx(str, fontSize) {
    let px = 0;
    for (const ch of String(str || "")) {
      if (/[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]/.test(ch)) px += fontSize * 1.02;
      else if (/[A-ZMW@#%&]/.test(ch)) px += fontSize * 0.64;
      else if (/[ilI1.,:;|!'` ]/.test(ch)) px += fontSize * 0.32;
      else px += fontSize * 0.54;
    }
    return px;
  }

  function trimToPx(str, fontSize, maxPx) {
    const s = String(str || "").trim();
    if (measureTextPx(s, fontSize) <= maxPx) return s;
    let out = "";
    for (const ch of s) {
      if (measureTextPx(`${out}${ch}…`, fontSize) > maxPx) break;
      out += ch;
    }
    return `${out.trim()}…`;
  }

  function splitBalanced(text, fontSize, maxPx) {
    const s = String(text || "").trim();
    if (measureTextPx(s, fontSize) <= maxPx) return [s];
    const hasSpaces = /\s/.test(s);
    if (hasSpaces) {
      const words = s.split(/\s+/);
      if (words.length >= 2) {
        let best = 1;
        let bestScore = Infinity;
        for (let i = 1; i < words.length; i++) {
          const w1 = measureTextPx(words.slice(0, i).join(" "), fontSize);
          const w2 = measureTextPx(words.slice(i).join(" "), fontSize);
          const score = Math.max(w1, w2) + Math.abs(w1 - w2) * 0.35;
          if (score < bestScore) {
            bestScore = score;
            best = i;
          }
        }
        return [
          trimToPx(words.slice(0, best).join(" "), fontSize, maxPx),
          trimToPx(words.slice(best).join(" "), fontSize, maxPx),
        ];
      }
    }
    const mid = Math.ceil(s.length / 2);
    return [trimToPx(s.slice(0, mid), fontSize, maxPx), trimToPx(s.slice(mid), fontSize, maxPx)];
  }

  function measureConceptCard(nd, lang) {
    const info = nd.info;
    const isAnchor = nd.isAnchor;
    const badgeExtra = isAnchor && nd.citeNum ? 24 : 0;
    const padX = 24;
    const minW = isAnchor ? 162 : 142;
    const maxW = isAnchor ? 236 : 244;

    if (lang === "bi" && info.hasZh) {
      const pSize = isAnchor ? 13.0 : 12.4;
      const sSize = 11.0;
      const subRaw = nd.isGlobalHub ? `${info.en} · 核心` : info.en;
      const primary = trimToPx(info.zh, pSize, maxW - padX - badgeExtra);
      const secondary = trimToPx(subRaw, sSize, maxW - padX);
      const pw = measureTextPx(primary, pSize) + badgeExtra;
      const sw = measureTextPx(secondary, sSize);
      return {
        mode: "bi",
        primaryLines: [primary],
        secondary,
        pSize,
        sSize,
        w: Math.round(Math.max(minW, Math.min(maxW, Math.max(pw, sw) + padX))),
        h: isAnchor ? 60 : 54,
      };
    }

    const text = lang === "en" ? info.en : info.hasZh ? info.zh : info.en;
    const pSize = lang === "en" ? (isAnchor ? 12.0 : 11.4) : isAnchor ? 13.0 : 12.3;
    const lines = splitBalanced(text, pSize, maxW - padX - badgeExtra);
    const maxLineW = Math.max(...lines.map((ln) => measureTextPx(ln, pSize))) + (lines.length === 1 ? badgeExtra : badgeExtra * 0.65);
    return {
      mode: "single",
      primaryLines: lines,
      secondary: "",
      pSize,
      sSize: 0,
      w: Math.round(Math.max(minW - 12, Math.min(maxW, maxLineW + padX))),
      h: lines.length === 1 ? (isAnchor ? 44 : 40) : isAnchor ? 56 : 50,
    };
  }

  function detectPaperAnchor(nd, docs) {
    if (!docs.length) return nd.degree >= 2;
    const low = nd.id.toLowerCase();
    for (const d of docs) {
      if (!(nd.docIndices || []).includes(d.index)) continue;
      const sn = getPaperShortName({ title: d.title, title_zh: d.title_zh }) || "";
      if (sn && sn.toLowerCase() === low) return true;
      if (low.length <= 16 && (d.title || "").toLowerCase().includes(`(${low})`)) return true;
    }
    return false;
  }

  function buildClusterTitle(docIndices, docs) {
    const list = (docIndices || [])
      .map((i) => docs.find((d) => d.index === i))
      .filter(Boolean);
    if (!list.length) return "概念主题组";
    const topics = [];
    const refs = [];
    for (const d of list.slice(0, 3)) {
      const sn = getPaperShortName({ title: d.title, title_zh: d.title_zh }) || (d.title_zh || d.doc_id || "").slice(0, 8);
      refs.push(`[${d.index + 1}] ${sn}`);
      if (d.topic && !topics.includes(d.topic)) topics.push(d.topic);
    }
    const suffix = list.length > 3 ? ` 等 ${list.length} 篇` : "";
    const lead = topics.slice(0, 1)[0] || "主题脉络";
    return `${lead} · ${refs.join(" · ")}${suffix}`;
  }

  function layoutSingleCluster(compNodes, compEdges) {
    const nmap = new Map(compNodes.map((n) => [n.id, n]));
    const inc = new Map(compNodes.map((n) => [n.id, []]));
    for (const e of compEdges) {
      inc.get(e.source)?.push({ edge: e, other: e.target, dir: "out" });
      inc.get(e.target)?.push({ edge: e, other: e.source, dir: "in" });
    }

    // Identify semantic center anchor nodes (paper anchors first, else highest-degree connectors)
    let anchors = compNodes
      .filter((n) => n.isAnchor)
      .sort((a, b) => a.primaryDoc - b.primaryDoc || b.degree - a.degree);
    if (!anchors.length) {
      const sorted = [...compNodes].sort((a, b) => b.degree - a.degree || a.primaryDoc - b.primaryDoc);
      anchors = [sorted[0]];
    }

    const col = new Map();
    const rowHint = new Map();
    const visited = new Set();
    const queue = [];
    anchors.forEach((a, i) => {
      col.set(a.id, 0);
      rowHint.set(a.id, i * 2);
      visited.add(a.id);
      queue.push(a.id);
    });

    const LEFT_IN_RELS = new Set(["PART-OF", "FEATURE-OF", "HYPONYM-OF"]);
    while (queue.length) {
      const u = queue.shift();
      const uc = col.get(u) || 0;
      const ur = rowHint.get(u) || 0;
      const neighbors = (inc.get(u) || []).sort((a, b) => a.edge.relation.localeCompare(b.edge.relation));
      let spreadIdx = 0;
      for (const { edge, other, dir } of neighbors) {
        if (visited.has(other)) continue;
        visited.add(other);
        let nc = uc;
        let nr = ur + (spreadIdx === 0 ? 0 : spreadIdx % 2 === 1 ? 0.65 : -0.65);
        if (edge.relation === "CONJUNCTION") {
          nc = uc;
          nr = ur - 1.1;
        } else if (dir === "in") {
          nc = LEFT_IN_RELS.has(edge.relation) ? uc - 1 : uc - 1;
        } else {
          nc = LEFT_IN_RELS.has(edge.relation) ? uc + 1 : uc + 1;
        }
        // Keep compact width when a single leaf extends to depth >= 2 on a mid-size cluster
        const otherDeg = (inc.get(other) || []).length;
        if (nc >= 2 && otherDeg === 1 && compNodes.length <= 5) {
          nc = uc;
          nr = ur + 1.15;
        } else if (nc <= -2 && otherDeg === 1 && compNodes.length <= 5) {
          nc = uc;
          nr = ur + 1.15;
        }
        col.set(other, nc);
        rowHint.set(other, nr);
        spreadIdx += 1;
        queue.push(other);
      }
    }

    // Handle stacked disconnected pairs merged from the same paper cleanly (source col -1, target col 0)
    const unvisited = compNodes.filter((n) => !visited.has(n.id));
    if (unvisited.length) {
      let baseRow = anchors.length * 2 + 1;
      for (const nd of unvisited) {
        if (visited.has(nd.id)) continue;
        const rels = inc.get(nd.id) || [];
        const out = rels.find((x) => x.dir === "out" && !visited.has(x.other));
        if (out) {
          col.set(nd.id, 0);
          rowHint.set(nd.id, baseRow);
          col.set(out.other, 1);
          rowHint.set(out.other, baseRow);
          visited.add(nd.id);
          visited.add(out.other);
          baseRow += 1.5;
        } else {
          col.set(nd.id, 0);
          rowHint.set(nd.id, baseRow);
          visited.add(nd.id);
          baseRow += 1.3;
        }
      }
    }

    const colMap = new Map();
    for (const nd of compNodes) {
      const c = col.get(nd.id) ?? 0;
      if (!colMap.has(c)) colMap.set(c, []);
      colMap.get(c).push(nd);
    }
    const sortedCols = Array.from(colMap.keys()).sort((a, b) => a - b);
    const gapX = state.graphLang === "en" ? 84 : 56;
    const gapY = 30;

    const colX = new Map();
    let cursorX = 0;
    sortedCols.forEach((ck, ci) => {
      const maxW = Math.max(...colMap.get(ck).map((n) => n.w));
      const cx = ci === 0 ? maxW / 2 : cursorX + gapX + maxW / 2;
      colX.set(ck, cx);
      cursorX = cx + maxW / 2;
    });

    // Place vertical positions guided by rowHint, centering anchors first then aligning neighbors smoothly
    const placedY = new Map();
    const placeColumn = (ck) => {
      const list = colMap.get(ck).sort((a, b) => (rowHint.get(a.id) ?? 0) - (rowHint.get(b.id) ?? 0) || a.primaryDoc - b.primaryDoc);
      // Desired y from already-placed connected neighbors when available
      const targets = list.map((nd) => {
        const linkedYs = (inc.get(nd.id) || [])
          .map((x) => placedY.get(x.other))
          .filter((v) => v !== undefined);
        const want = linkedYs.length ? linkedYs.reduce((s, v) => s + v, 0) / linkedYs.length : (rowHint.get(nd.id) ?? 0) * 62;
        return { nd, want };
      });
      // Resolve vertical overlaps symmetrically while staying near desired positions
      const ys = targets.map((t) => t.want);
      for (let i = 1; i < targets.length; i++) {
        const minSep = (targets[i - 1].nd.h + targets[i].nd.h) / 2 + gapY;
        if (ys[i] - ys[i - 1] < minSep) ys[i] = ys[i - 1] + minSep;
      }
      if (targets.length > 1) {
        const wantMid = (targets[0].want + targets[targets.length - 1].want) / 2;
        const curMid = (ys[0] + ys[ys.length - 1]) / 2;
        const shift = wantMid - curMid;
        for (let i = 0; i < ys.length; i++) ys[i] += shift;
      }
      targets.forEach((t, i) => {
        t.nd.x = colX.get(ck);
        t.nd.y = ys[i];
        placedY.set(t.nd.id, ys[i]);
      });
    };

    // Place center column first, then outward columns so satellites hug their parent anchor vertically
    const order = [...sortedCols].sort((a, b) => Math.abs(a) - Math.abs(b) || a - b);
    order.forEach(placeColumn);

    // Extra breathing gap when two stacked nodes in the same column share a direct vertical edge (for the pill label!)
    for (const ck of sortedCols) {
      const list = colMap.get(ck).sort((a, b) => a.y - b.y);
      for (let i = 1; i < list.length; i++) {
        const prev = list[i - 1];
        const curr = list[i];
        const direct = compEdges.some((e) => (e.source === prev.id && e.target === curr.id) || (e.source === curr.id && e.target === prev.id));
        const minSep = (prev.h + curr.h) / 2 + (direct ? 48 : gapY);
        if (curr.y - prev.y < minSep) {
          const delta = minSep - (curr.y - prev.y);
          for (let j = i; j < list.length; j++) list[j].y += delta;
        }
      }
    }

    // Normalize coordinates relative to padded cluster box (top header room for label)
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const nd of compNodes) {
      minX = Math.min(minX, nd.x - nd.w / 2);
      maxX = Math.max(maxX, nd.x + nd.w / 2);
      minY = Math.min(minY, nd.y - nd.h / 2);
      maxY = Math.max(maxY, nd.y + nd.h / 2);
    }
    const padL = 16, padR = 16, padT = 40, padB = 18;
    for (const nd of compNodes) {
      nd.x = nd.x - minX + padL;
      nd.y = nd.y - minY + padT;
    }
    return {
      nodes: compNodes,
      edges: compEdges,
      w: Math.round(maxX - minX + padL + padR),
      h: Math.round(maxY - minY + padT + padB),
    };
  }

  function computeClusteredLayout(nodes, edges, docs, stageW, stageH) {
    if (!nodes.length) return [];
    const nmap = new Map(nodes.map((n) => [n.id, n]));
    const adj = new Map(nodes.map((n) => [n.id, new Set()]));
    for (const e of edges) {
      adj.get(e.source)?.add(e.target);
      adj.get(e.target)?.add(e.source);
    }

    // 1. Connected components via BFS
    const seen = new Set();
    const rawComps = [];
    for (const nd of nodes) {
      if (seen.has(nd.id)) continue;
      const cNodes = [];
      const q = [nd.id];
      seen.add(nd.id);
      while (q.length) {
        const u = q.shift();
        cNodes.push(nmap.get(u));
        for (const v of adj.get(u) || []) {
          if (!seen.has(v)) {
            seen.add(v);
            q.push(v);
          }
        }
      }
      const idSet = new Set(cNodes.map((x) => x.id));
      const cEdges = edges.filter((e) => idSet.has(e.source) && idSet.has(e.target));
      const dSet = Array.from(new Set(cEdges.flatMap((e) => e.docIndices || []))).sort((a, b) => a - b);
      rawComps.push({ nodes: cNodes, edges: cEdges, docIndices: dSet });
    }

    // 2. Merge tiny <=2-node fragments that belong strictly to the same single paper
    const merged = [];
    const singlePaperBuckets = new Map();
    for (const c of rawComps) {
      if (c.nodes.length <= 2 && c.docIndices.length === 1) {
        const dk = c.docIndices[0];
        if (!singlePaperBuckets.has(dk)) singlePaperBuckets.set(dk, { nodes: [], edges: [], docIndices: [dk] });
        const b = singlePaperBuckets.get(dk);
        b.nodes.push(...c.nodes);
        b.edges.push(...c.edges);
      } else {
        merged.push(c);
      }
    }
    for (const b of singlePaperBuckets.values()) merged.push(b);

    // 3. Layout each cluster neatly and sort hero (most papers / nodes) first
    const boxes = merged.map((c) => {
      const laid = layoutSingleCluster(c.nodes, c.edges);
      const minDoc = c.docIndices.length ? c.docIndices[0] : 999;
      return {
        ...laid,
        docIndices: c.docIndices,
        minDoc,
        title: buildClusterTitle(c.docIndices, docs),
      };
    });
    boxes.sort((a, b) => b.docIndices.length - a.docIndices.length || b.nodes.length - a.nodes.length || a.minDoc - b.minDoc);

    // 4. Shelf-pack selecting the row width that maximizes clear readable fit scale inside the live stage
    const gap = 18;
    const totalArea = boxes.reduce((s, b) => s + (b.w + gap) * (b.h + gap), 0);
    const maxBoxW = Math.max(...boxes.map((b) => b.w));
    const sumW = boxes.reduce((s, b) => s + b.w + gap, 0);
    const aspect = Math.max(0.85, stageW / Math.max(280, stageH));
    const idealW = Math.sqrt(totalArea * aspect);
    const candidates = [maxBoxW, idealW * 0.82, idealW * 0.96, idealW * 1.1, idealW * 1.26, idealW * 1.44, sumW];
    if (boxes.length >= 2) candidates.push(boxes[0].w + boxes[1].w + gap + 2);
    if (boxes.length >= 4) candidates.push(Math.max(boxes[0].w + boxes[1].w, boxes[2].w + boxes[3].w) + gap + 4);

    const simulatePack = (limitW) => {
      const rows = [];
      for (const b of boxes) {
        let placedRow = rows.find((r) => r.w + gap + b.w <= limitW);
        if (!placedRow) {
          placedRow = { items: [], w: 0, h: 0 };
          rows.push(placedRow);
        }
        placedRow.items.push(b);
        placedRow.w = placedRow.items.length === 1 ? b.w : placedRow.w + gap + b.w;
        placedRow.h = Math.max(placedRow.h, b.h);
      }
      const totW = Math.max(...rows.map((r) => r.w));
      const totH = rows.reduce((s, r) => s + r.h, 0) + gap * Math.max(0, rows.length - 1);
      const availW = Math.max(200, stageW - 48);
      const availH = Math.max(200, stageH - 76);
      const scale = Math.min(availW / Math.max(120, totW), availH / Math.max(120, totH));
      return { rows, totW, totH, scale };
    };

    let best = simulatePack(candidates[0]);
    for (let i = 1; i < candidates.length; i++) {
      const cand = simulatePack(candidates[i]);
      const fewerRows = cand.rows.length < best.rows.length;
      if (cand.scale > best.scale + 0.004 || (fewerRows && cand.scale >= best.scale * 0.96)) {
        best = cand;
      }
    }

    // Apply row coordinates and center narrower rows subtly for balanced visual gravity
    let yCur = 0;
    const clusters = [];
    let cid = 0;
    for (const r of best.rows) {
      let xCur = (best.totW - r.w) / 2;
      for (const b of r.items) {
        const theme = CLUSTER_THEMES[Math.min(cid, CLUSTER_THEMES.length - 1)];
        for (const nd of b.nodes) {
          nd.x += xCur;
          nd.y += yCur;
          nd.clusterId = cid;
          nd.theme = theme;
        }
        const titleMaxPx = Math.max(120, b.w - 32);
        clusters.push({
          id: cid,
          x: xCur,
          y: yCur,
          w: b.w,
          h: b.h,
          nodes: b.nodes,
          title: trimToPx(b.title, 11.2, titleMaxPx),
          fullTitle: b.title,
          theme,
        });
        xCur += b.w + gap;
        cid += 1;
      }
      yCur += r.h + gap;
    }
    return clusters;
  }

  function edgeGeometry(e, s, t) {
    const dx = t.x - s.x;
    const dy = t.y - s.y;
    const horiz = Math.abs(dx) >= Math.abs(dy) * 0.9;
    const off = e.curveOffset || 0;

    if (horiz) {
      const dir = dx >= 0 ? 1 : -1;
      const x0 = s.x + dir * (s.w / 2 + 1);
      const y0 = s.y + off * 0.35;
      const x1 = t.x - dir * (t.w / 2 + 6);
      const y1 = t.y + off * 0.35;
      const span = Math.max(24, Math.abs(x1 - x0) * 0.46);
      const c1x = x0 + dir * span;
      const c1y = y0 + off * 0.25;
      const c2x = x1 - dir * span;
      const c2y = y1 + off * 0.25;
      return {
        d: `M ${x0.toFixed(1)} ${y0.toFixed(1)} C ${c1x.toFixed(1)} ${c1y.toFixed(1)}, ${c2x.toFixed(1)} ${c2y.toFixed(1)}, ${x1.toFixed(1)} ${y1.toFixed(1)}`,
        mx: 0.125 * x0 + 0.375 * c1x + 0.375 * c2x + 0.125 * x1,
        my: 0.125 * y0 + 0.375 * c1y + 0.375 * c2y + 0.125 * y1,
      };
    }

    const dir = dy >= 0 ? 1 : -1;
    const x0 = s.x + off * 0.35;
    const y0 = s.y + dir * (s.h / 2 + 1);
    const x1 = t.x + off * 0.35;
    const y1 = t.y - dir * (t.h / 2 + 6);
    const span = Math.max(18, Math.abs(y1 - y0) * 0.45);
    const c1x = x0 + off * 0.35;
    const c1y = y0 + dir * span;
    const c2x = x1 + off * 0.35;
    const c2y = y1 - dir * span;
    return {
      d: `M ${x0.toFixed(1)} ${y0.toFixed(1)} C ${c1x.toFixed(1)} ${c1y.toFixed(1)}, ${c2x.toFixed(1)} ${c2y.toFixed(1)}, ${x1.toFixed(1)} ${y1.toFixed(1)}`,
      mx: 0.125 * x0 + 0.375 * c1x + 0.375 * c2x + 0.125 * x1,
      my: 0.125 * y0 + 0.375 * c1y + 0.375 * c2y + 0.125 * y1,
    };
  }

  function updateKgSvgViewportSize() {
    const stage = $("#kg-stage");
    const svg = $("#kg-svg");
    if (!stage || !svg) return state.kgSize;
    const rect = stage.getBoundingClientRect();
    const w = Math.max(360, Math.round(rect.width || state.kgSize.w || 960));
    const h = Math.max(380, Math.round(rect.height || state.kgSize.h || 560));
    state.kgSize = { w, h };
    svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
    return state.kgSize;
  }

  function updateClusterBoxDom(cluster) {
    if (!cluster || !cluster._rect) return;
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const nd of cluster.nodes) {
      minX = Math.min(minX, nd.x - nd.w / 2);
      maxX = Math.max(maxX, nd.x + nd.w / 2);
      minY = Math.min(minY, nd.y - nd.h / 2);
      maxY = Math.max(maxY, nd.y + nd.h / 2);
    }
    cluster.x = minX - 16;
    cluster.y = minY - 40;
    cluster.w = maxX - minX + 32;
    cluster.h = maxY - minY + 58;
    cluster._rect.setAttribute("x", cluster.x.toFixed(1));
    cluster._rect.setAttribute("y", cluster.y.toFixed(1));
    cluster._rect.setAttribute("width", cluster.w.toFixed(1));
    cluster._rect.setAttribute("height", cluster.h.toFixed(1));
    if (cluster._lbl) {
      cluster._lbl.setAttribute("x", (cluster.x + 16).toFixed(1));
      cluster._lbl.setAttribute("y", (cluster.y + 23).toFixed(1));
    }
  }

  function buildAndRenderGraph() {
    const triples = getFilteredTriples();
    const docs = state.kgPayload?.docs || [];
    const svg = $("#kg-svg");
    const emptyEl = $("#kg-empty");
    const metaEl = $("#graph-stats-sub");
    if (!svg) return;
    if (!triples.length) {
      svg.innerHTML = "";
      state.kgNodes = [];
      state.kgEdges = [];
      state.kgClusters = [];
      emptyEl?.classList.remove("hidden");
      if (metaEl) metaEl.textContent = "0 个知识点 · 0 条关系";
      return;
    }
    emptyEl?.classList.add("hidden");

    const { w: stageW, h: stageH } = updateKgSvgViewportSize();
    const nmap = new Map();
    const pairCnt = new Map();
    const ensure = (name, role, docIndices) => {
      if (!nmap.has(name)) {
        const info = getConceptInfo(name);
        const mergedDocs = Array.from(new Set([...(info.docIndices || []), ...(docIndices || [])])).sort((a, b) => a - b);
        nmap.set(name, {
          id: name,
          info,
          docIndices: mergedDocs,
          primaryDoc: mergedDocs.length ? mergedDocs[0] : 999,
          citeNum: mergedDocs.length ? mergedDocs[0] + 1 : null,
          inDeg: 0,
          outDeg: 0,
          degree: 0,
          x: 0,
          y: 0,
        });
      }
      const nd = nmap.get(name);
      for (const di of docIndices || []) {
        if (!nd.docIndices.includes(di)) nd.docIndices.push(di);
      }
      nd.docIndices.sort((a, b) => a - b);
      if (nd.docIndices.length) {
        nd.primaryDoc = nd.docIndices[0];
        nd.citeNum = nd.docIndices[0] + 1;
      }
      if (role === "head") nd.outDeg += 1;
      else nd.inDeg += 1;
      nd.degree += 1;
    };

    const edges = triples.map((t) => {
      ensure(t.head, "head", t.doc_indices);
      ensure(t.tail, "tail", t.doc_indices);
      const pk = [t.head, t.tail].sort().join("||");
      const seq = pairCnt.get(pk) || 0;
      pairCnt.set(pk, seq + 1);
      return {
        id: t.id,
        source: t.head,
        target: t.tail,
        relation: t.relation,
        color: t.color,
        bg: t.bg,
        border: t.border,
        docIndices: t.doc_indices || [],
        recovered: t.recovered_by_retry,
        pk,
        seq,
      };
    });
    edges.forEach((e) => {
      const tot = pairCnt.get(e.pk) || 1;
      e.curveOffset = tot === 1 ? 0 : (e.seq - (tot - 1) / 2) * 34;
    });

    const nodes = Array.from(nmap.values());
    const maxDeg = Math.max(...nodes.map((n) => n.degree), 1);
    let hubAssigned = false;
    nodes.forEach((nd) => {
      nd.isAnchor = detectPaperAnchor(nd, docs);
      if (!hubAssigned && nd.degree >= 3 && nd.degree === maxDeg) {
        nd.isGlobalHub = true;
        nd.isAnchor = true;
        hubAssigned = true;
      } else {
        nd.isGlobalHub = false;
      }
      Object.assign(nd, measureConceptCard(nd, state.graphLang));
    });

    const clusters = computeClusteredLayout(nodes, edges, docs, stageW, stageH);
    state.kgNodes = nodes;
    state.kgEdges = edges;
    state.kgClusters = clusters;

    const scopeCtx = getScopedGraphContext();
    const seedNodes = scopeCtx.seedNodes;
    const paperCount = new Set(triples.flatMap((t) => t.doc_indices || [])).size || docs.length;
    if (metaEl && state.graphMode !== "single") {
      metaEl.textContent = scopeCtx.focusLabel
        ? `聚焦「${scopeCtx.focusLabel}」(1 跳) · ${nodes.length} 个知识点 · ${edges.length} 条关系`
        : `${paperCount} 篇文献 · ${nodes.length} 个核心知识点 · ${edges.length} 条逻辑关系`;
    }

    const UI_FONT = '"Noto Sans SC", "Inter", "PingFang SC", "Microsoft YaHei UI", sans-serif';
    const MONO_FONT = '"Cascadia Code", "JetBrains Mono", "Consolas", ui-monospace, monospace';

    svg.innerHTML = "";
    const defs = svgEl("defs");
    const sh = svgEl("filter", { id: "kg-card-shadow", x: "-8%", y: "-14%", width: "116%", height: "136%" });
    sh.appendChild(svgEl("feDropShadow", { dx: "0", dy: "1.4", stdDeviation: "2.2", "flood-color": "#0f172a", "flood-opacity": "0.048" }));
    defs.appendChild(sh);

    const relColors = new Map(edges.map((e) => [e.relation, relMeta(e.relation).color || e.color]));
    for (const [rel, color] of relColors.entries()) {
      const mk = svgEl("marker", { id: `arrow-${rel}`, viewBox: "0 0 10 10", refX: "8.2", refY: "5", markerWidth: "5.8", markerHeight: "5.8", orient: "auto-start-reverse" });
      mk.appendChild(svgEl("path", { d: "M 0 1.4 L 8.8 5 L 0 8.6 z", fill: color }));
      defs.appendChild(mk);
    }
    svg.appendChild(defs);

    const vp = svgEl("g", { id: "kg-viewport" });
    const cLayer = svgEl("g");
    const eLayer = svgEl("g");
    const nLayer = svgEl("g");
    vp.append(cLayer, eLayer, nLayer);
    svg.appendChild(vp);

    // 1. Subtle dashed theme cluster regions
    for (const cl of clusters) {
      const cg = svgEl("g", { class: "kg-cluster-box" });
      const rect = svgEl("rect", {
        x: cl.x.toFixed(1),
        y: cl.y.toFixed(1),
        width: cl.w.toFixed(1),
        height: cl.h.toFixed(1),
        rx: 15,
        fill: cl.theme.fill,
        stroke: cl.theme.stroke,
        "stroke-width": 1.05,
        "stroke-dasharray": "5 4",
      });
      const lbl = svgEl(
        "text",
        {
          x: (cl.x + 16).toFixed(1),
          y: (cl.y + 23).toFixed(1),
          "font-size": 11.2,
          "font-weight": 600,
          fill: cl.theme.label,
          "font-family": UI_FONT,
        },
        cl.title
      );
      cg.append(rect, lbl);
      cl._el = cg;
      cl._rect = rect;
      cl._lbl = lbl;
      cLayer.appendChild(cg);
    }

    // 2. Smooth cubic edges with clean white halo pill labels
    const placedLabels = [];
    for (const e of edges) {
      const rm = relMeta(e.relation);
      const eColor = rm.color || e.color;
      const eBorder = rm.border || e.border;
      const s = nmap.get(e.source);
      const t = nmap.get(e.target);
      const geom = edgeGeometry(e, s, t);
      const disp = formatRelLabel(e.relation);
      const isEn = state.graphLang === "en";
      const lblSize = 11;
      const lblW = Math.max(40, Math.round(measureTextPx(disp, lblSize) + (isEn ? 16 : 14)));
      const lblH = 21;
      let lx = geom.mx;
      let ly = geom.my;
      for (const pl of placedLabels) {
        if (Math.abs(lx - pl.x) < (lblW + pl.w) / 2 + 4 && Math.abs(ly - pl.y) < lblH + 4) {
          ly += ly >= pl.y ? lblH + 5 : -(lblH + 5);
        }
      }
      placedLabels.push({ x: lx, y: ly, w: lblW });

      const g = svgEl("g", { class: "kg-edge" });
      const hitPath = svgEl("path", { d: geom.d, fill: "none", stroke: "transparent", "stroke-width": 14 });
      const path = svgEl("path", {
        d: geom.d,
        fill: "none",
        stroke: eColor,
        "stroke-width": 1.5,
        "stroke-opacity": "0.84",
        "stroke-dasharray": e.recovered ? "5 3" : null,
        "marker-end": `url(#arrow-${e.relation})`,
      });
      const lblBg = svgEl("rect", {
        x: (lx - lblW / 2).toFixed(1),
        y: (ly - lblH / 2).toFixed(1),
        width: lblW,
        height: lblH,
        rx: 10.5,
        fill: "#ffffff",
        stroke: eBorder,
        "stroke-width": 1,
      });
      const lblTxt = svgEl(
        "text",
        {
          x: lx.toFixed(1),
          y: (ly + 3.8).toFixed(1),
          "text-anchor": "middle",
          "font-size": lblSize,
          "font-weight": 600,
          fill: eColor,
          "font-family": isEn ? MONO_FONT : UI_FONT,
        },
        disp
      );
      g.append(hitPath, path, lblBg, lblTxt);
      g.onclick = (evt) => {
        evt.stopPropagation();
        hideTooltip();
        selectTriple(state.selectedTripleId === e.id ? null : e.id);
      };
      g.onmouseenter = (evt) => {
        const hs = formatConceptInline(e.source, "bi");
        const ts = formatConceptInline(e.target, "bi");
        showTooltip(evt, `<strong>${esc(hs)}</strong><br/>→ ${esc(rm.zh_full || rm.zh)} (${esc(e.relation)})<br/>→ <strong>${esc(ts)}</strong>`);
      };
      g.onmousemove = moveTooltip;
      g.onmouseleave = hideTooltip;
      e._els = { g, hitPath, path, lblBg, lblTxt, lblW, lblH };
      eLayer.appendChild(g);
    }

    // 3. Clean hierarchical bilingual concept cards
    for (const nd of nodes) {
      const theme = nd.theme || CLUSTER_THEMES[2];
      const isNeighborOnly = seedNodes && !seedNodes.has(nd.id);
      const fill = nd.isAnchor ? theme.anchorFill : "#ffffff";
      const stroke = nd.isGlobalHub
        ? "#1e4388"
        : nd.isAnchor
        ? theme.anchorStroke
        : isNeighborOnly
        ? "#cbd5e1"
        : "#cbd5e1";
      const strokeW = nd.isGlobalHub ? 1.85 : nd.isAnchor ? 1.4 : 1.1;

      const g = svgEl("g", {
        class: "kg-node",
        transform: `translate(${nd.x.toFixed(1)}, ${nd.y.toFixed(1)})`,
      });
      const bgRect = svgEl("rect", {
        class: "kg-node-rect",
        x: (-nd.w / 2).toFixed(1),
        y: (-nd.h / 2).toFixed(1),
        width: nd.w,
        height: nd.h,
        rx: nd.isAnchor ? 11 : 9,
        fill,
        stroke,
        "stroke-width": strokeW,
        "stroke-dasharray": isNeighborOnly ? "4 3" : null,
        filter: "url(#kg-card-shadow)",
      });
      g.appendChild(bgRect);

      let titleShiftX = 0;
      if (nd.isAnchor && nd.citeNum) {
        const bw = nd.citeNum >= 10 ? 22 : 18;
        const bh = 15;
        const bx = -nd.w / 2 + 10;
        const by = nd.mode === "bi" ? -nd.h / 2 + 10 : -bh / 2;
        g.appendChild(svgEl("rect", { x: bx.toFixed(1), y: by.toFixed(1), width: bw, height: bh, rx: 4, fill: theme.badgeBg }));
        g.appendChild(
          svgEl(
            "text",
            {
              x: (bx + bw / 2).toFixed(1),
              y: (by + 10.7).toFixed(1),
              "text-anchor": "middle",
              "font-size": 8.9,
              "font-weight": 700,
              fill: "#ffffff",
              "font-family": MONO_FONT,
            },
            String(nd.citeNum)
          )
        );
        titleShiftX = (bw + 6) / 2;
      }

      if (nd.mode === "bi") {
        g.appendChild(
          svgEl(
            "text",
            {
              x: titleShiftX.toFixed(1),
              y: nd.isAnchor ? "-3.6" : "-4.0",
              "text-anchor": "middle",
              "font-size": nd.pSize,
              "font-weight": nd.isAnchor ? 700 : 600,
              fill: "#0f172a",
              "font-family": UI_FONT,
            },
            nd.primaryLines[0]
          )
        );
        g.appendChild(
          svgEl(
            "text",
            {
              x: "0",
              y: nd.isAnchor ? "15.8" : "14.4",
              "text-anchor": "middle",
              "font-size": nd.sSize,
              "font-weight": nd.isAnchor ? 600 : 400,
              fill: nd.isAnchor ? theme.anchorStroke : "#4b5563",
              "font-family": UI_FONT,
            },
            nd.secondary
          )
        );
      } else if (nd.primaryLines.length === 1) {
        g.appendChild(
          svgEl(
            "text",
            {
              x: titleShiftX.toFixed(1),
              y: "4.3",
              "text-anchor": "middle",
              "font-size": nd.pSize,
              "font-weight": nd.isAnchor ? 700 : 600,
              fill: "#0f172a",
              "font-family": UI_FONT,
            },
            nd.primaryLines[0]
          )
        );
      } else {
        const tx = svgEl("text", {
          x: (titleShiftX * 0.55).toFixed(1),
          y: "-3.6",
          "text-anchor": "middle",
          "font-size": nd.pSize,
          "font-weight": nd.isAnchor ? 700 : 600,
          fill: "#0f172a",
          "font-family": UI_FONT,
        });
        tx.appendChild(svgEl("tspan", { x: (titleShiftX * 0.55).toFixed(1), dy: 0 }, nd.primaryLines[0]));
        tx.appendChild(svgEl("tspan", { x: (titleShiftX * 0.55).toFixed(1), dy: 15 }, nd.primaryLines[1]));
        g.appendChild(tx);
      }

      let dragging = false, moved = false, suppressClick = false, sp = null, op = null;
      g.addEventListener("pointerdown", (evt) => {
        evt.stopPropagation();
        dragging = true;
        moved = false;
        suppressClick = false;
        try { g.setPointerCapture(evt.pointerId); } catch (_) {}
        sp = clientToSvg(evt);
        op = { x: nd.x, y: nd.y };
      });
      g.addEventListener("pointermove", (evt) => {
        if (!dragging) return;
        const c = clientToSvg(evt);
        const dx = (c.x - sp.x) / state.kgTransform.scale;
        const dy = (c.y - sp.y) / state.kgTransform.scale;
        if (Math.hypot(dx, dy) > 3) {
          moved = true;
          hideTooltip();
        }
        nd.x = op.x + dx;
        nd.y = op.y + dy;
        g.setAttribute("transform", `translate(${nd.x.toFixed(1)}, ${nd.y.toFixed(1)})`);
        updateClusterBoxDom(clusters[nd.clusterId]);
        for (const e of edges) {
          if (e.source !== nd.id && e.target !== nd.id) continue;
          const gm = edgeGeometry(e, nmap.get(e.source), nmap.get(e.target));
          e._els.hitPath.setAttribute("d", gm.d);
          e._els.path.setAttribute("d", gm.d);
          e._els.lblBg.setAttribute("x", (gm.mx - e._els.lblW / 2).toFixed(1));
          e._els.lblBg.setAttribute("y", (gm.my - e._els.lblH / 2).toFixed(1));
          e._els.lblTxt.setAttribute("x", gm.mx.toFixed(1));
          e._els.lblTxt.setAttribute("y", (gm.my + 3.8).toFixed(1));
        }
      });
      g.addEventListener("pointerup", (evt) => {
        if (!dragging) return;
        dragging = false;
        try { g.releasePointerCapture(evt.pointerId); } catch (_) {}
        if (moved) suppressClick = true;
      });
      g.addEventListener("click", (evt) => {
        evt.stopPropagation();
        if (suppressClick) {
          suppressClick = false;
          return;
        }
        hideTooltip();
        selectNode(nd.id);
      });
      g.onmouseenter = (evt) => {
        state.hoveredNode = nd.id;
        applyGraphHighlight();
        const title = nd.info.hasZh ? `${nd.info.zh}（${nd.info.en}）` : nd.info.en;
        const hint = nd.info.desc ? `<br/><span style="opacity:0.88;">${esc(nd.info.desc.slice(0, 48))}${nd.info.desc.length > 48 ? "…" : ""}</span>` : "";
        showTooltip(evt, `<strong>${esc(title)}</strong>${hint}<br/><span style="opacity:0.7;">点击查看释义与溯源</span>`);
      };
      g.onmousemove = moveTooltip;
      g.onmouseleave = () => {
        hideTooltip();
        if (state.hoveredNode === nd.id) {
          state.hoveredNode = null;
          applyGraphHighlight();
        }
      };
      nd._el = g;
      nd._rect = bgRect;
      nd._baseStroke = stroke;
      nd._baseStrokeW = strokeW;
      nLayer.appendChild(g);
    }

    svg.onclick = (evt) => {
      if (evt.target.closest(".kg-node") || evt.target.closest(".kg-edge")) return;
      setKgChainMenuOpen(false);
      if (state.selectedTripleId || state.selectedNode || state.selectedPathEdgeIds) {
        clearKgSelection();
      }
    };
    fitKgToView();
    applyGraphHighlight();
  }

  function applyGraphHighlight() {
    const tid = state.selectedTripleId;
    const lockedNid = state.selectedNode;
    const pids = state.selectedPathEdgeIds;
    const nid = lockedNid || (!tid && !pids?.length ? state.hoveredNode : null);
    if (!tid && !nid && !pids?.length) {
      state.kgNodes.forEach((n) => {
        n._el?.classList.remove("kg-dim");
        n._rect?.setAttribute("stroke", n._baseStroke);
        n._rect?.setAttribute("stroke-width", String(n._baseStrokeW));
      });
      state.kgEdges.forEach((e) => e._els?.g.classList.remove("kg-dim"));
      state.kgClusters.forEach((c) => c._el?.classList.remove("kg-cluster-dim"));
      return;
    }
    const aN = new Set();
    const aE = new Set();
    if (pids?.length) {
      const ps = new Set(pids);
      state.kgEdges.forEach((e) => {
        if (ps.has(e.id)) {
          aE.add(e.id);
          aN.add(e.source);
          aN.add(e.target);
        }
      });
    } else if (tid) {
      const e = state.kgEdges.find((x) => x.id === tid);
      if (e) {
        aE.add(e.id);
        aN.add(e.source);
        aN.add(e.target);
      }
    } else if (nid) {
      aN.add(nid);
      state.kgEdges.forEach((e) => {
        if (e.source === nid || e.target === nid) {
          aE.add(e.id);
          aN.add(e.source);
          aN.add(e.target);
        }
      });
    }
    const activeClusters = new Set();
    state.kgNodes.forEach((n) => {
      const hit = aN.has(n.id);
      if (hit) activeClusters.add(n.clusterId);
      n._el?.classList.toggle("kg-dim", !hit);
      if (nid && n.id === nid) {
        n._rect?.setAttribute("stroke", "#1e4388");
        n._rect?.setAttribute("stroke-width", "2.3");
      } else {
        n._rect?.setAttribute("stroke", n._baseStroke);
        n._rect?.setAttribute("stroke-width", String(n._baseStrokeW));
      }
    });
    state.kgEdges.forEach((e) => e._els?.g.classList.toggle("kg-dim", !aE.has(e.id)));
    state.kgClusters.forEach((c) => c._el?.classList.toggle("kg-cluster-dim", !activeClusters.has(c.id)));
  }

  function clientToSvg(evt) {
    const r = $("#kg-svg").getBoundingClientRect();
    const { w, h } = state.kgSize;
    return {
      x: ((evt.clientX - r.left) / Math.max(r.width, 1)) * w,
      y: ((evt.clientY - r.top) / Math.max(r.height, 1)) * h,
    };
  }

  function applyKgTransform() {
    const vp = $("#kg-viewport");
    if (vp) {
      vp.setAttribute(
        "transform",
        `translate(${state.kgTransform.x.toFixed(1)}, ${state.kgTransform.y.toFixed(1)}) scale(${state.kgTransform.scale.toFixed(3)})`
      );
    }
  }

  function fitKgToView() {
    if (!state.kgNodes.length) return;
    const { w: stageW, h: stageH } = updateKgSvgViewportSize();
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    if (state.kgClusters.length) {
      state.kgClusters.forEach((c) => {
        minX = Math.min(minX, c.x);
        maxX = Math.max(maxX, c.x + c.w);
        minY = Math.min(minY, c.y);
        maxY = Math.max(maxY, c.y + c.h);
      });
    } else {
      state.kgNodes.forEach((n) => {
        minX = Math.min(minX, n.x - n.w / 2);
        maxX = Math.max(maxX, n.x + n.w / 2);
        minY = Math.min(minY, n.y - n.h / 2);
        maxY = Math.max(maxY, n.y + n.h / 2);
      });
    }
    const hasChainChip = $("#kg-chain-wrap") && !$("#kg-chain-wrap").classList.contains("hidden");
    const padX = 24;
    const padTop = hasChainChip ? 50 : 22;
    const padBot = 48;
    const contentW = Math.max(120, maxX - minX);
    const contentH = Math.max(120, maxY - minY);
    const availW = Math.max(160, stageW - padX * 2);
    const availH = Math.max(160, stageH - padTop - padBot);
    const scale = Math.min(1.16, Math.max(0.18, Math.min(availW / contentW, availH / contentH)));
    state.kgTransform = {
      scale,
      x: padX + (availW - contentW * scale) / 2 - minX * scale,
      y: padTop + (availH - contentH * scale) / 2 - minY * scale,
    };
    applyKgTransform();
  }

  function zoomKg(factor, anchor = null) {
    const os = state.kgTransform.scale;
    const ns = Math.max(0.24, Math.min(2.4, os * factor));
    const ratio = ns / os;
    const ax = anchor ? anchor.x : state.kgSize.w / 2;
    const ay = anchor ? anchor.y : state.kgSize.h / 2;
    state.kgTransform = {
      scale: ns,
      x: ax - (ax - state.kgTransform.x) * ratio,
      y: ay - (ay - state.kgTransform.y) * ratio,
    };
    applyKgTransform();
  }

  function initKgPanZoom() {
    const svg = $("#kg-svg");
    const stage = $("#kg-stage");
    if (!svg) return;
    let pan = false, ps = null, ot = null;
    svg.addEventListener("pointerdown", (e) => {
      if (e.target.closest(".kg-node") || e.target.closest(".kg-edge")) return;
      pan = true;
      ps = clientToSvg(e);
      ot = { ...state.kgTransform };
      svg.setPointerCapture(e.pointerId);
    });
    svg.addEventListener("pointermove", (e) => {
      if (!pan) return;
      const c = clientToSvg(e);
      state.kgTransform.x = ot.x + (c.x - ps.x);
      state.kgTransform.y = ot.y + (c.y - ps.y);
      applyKgTransform();
    });
    svg.addEventListener("pointerup", (e) => {
      if (!pan) return;
      pan = false;
      try { svg.releasePointerCapture(e.pointerId); } catch (_) {}
    });
    svg.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        zoomKg(e.deltaY < 0 ? 1.1 : 0.91, clientToSvg(e));
      },
      { passive: false }
    );
    if (stage && typeof ResizeObserver !== "undefined") {
      let resizeTimer = null;
      const ro = new ResizeObserver(() => {
        if (state.activeView !== "graph" || state.graphMode === "single" || !state.kgPayload) return;
        const rect = stage.getBoundingClientRect();
        if (rect.width < 120 || rect.height < 120) return;
        if (Math.abs(rect.width - state.kgSize.w) < 6 && Math.abs(rect.height - state.kgSize.h) < 6) return;
        clearTimeout(resizeTimer);
        resizeTimer = setTimeout(() => buildAndRenderGraph(), 90);
      });
      ro.observe(stage);
    }
  }

  // -------------------- Single-Sentence Extractor Sub-Pane --------------------
  const STOP_WORDS = new Set(["in", "this", "paper", "we", "propose", "to", "improve", "performance", "at", "the", "a", "an", "of", "for", "and", "or", "is", "are", "was", "were", "as", "into", "on", "with", "from", "by", "that", "which", "much", "than", "show", "shows", "however", "suffers", "lack", "serves", "both", "our", "their", "these", "also", "been", "can", "will", "using", "used", "based", "experiments"]);

  function renderSuggestChips() {
    const text = $("#plain-sent-input").value;
    const chunks = text.replace(/[^\w\s\-+()]/g, " | ").split("|");
    const cands = [], seen = new Set();
    for (const ch of chunks) {
      let buf = [];
      const flush = () => {
        const ph = buf.join(" ").trim();
        if (ph.length >= 3 && !seen.has(ph.toLowerCase()) && text.includes(ph)) { seen.add(ph.toLowerCase()); cands.push(ph); }
        buf = [];
      };
      for (const w of ch.trim().split(/\s+/).filter(Boolean)) {
        if (STOP_WORDS.has(w.toLowerCase())) flush();
        else { buf.push(w); if (buf.length >= 4) flush(); }
      }
      flush();
    }
    const wrap = $("#suggest-chips");
    wrap.innerHTML = cands.slice(0, 8).map((c) => `<button class="sug-chip" data-ph="${esc(c)}" type="button">${esc(c)}</button>`).join("");
    wrap.onclick = (e) => {
      const b = e.target.closest(".sug-chip");
      if (!b) return;
      if (state.nextSuggestTarget === "head") { $("#head-ent-input").value = b.dataset.ph; state.nextSuggestTarget = "tail"; }
      else { $("#tail-ent-input").value = b.dataset.ph; state.nextSuggestTarget = "head"; }
      updateLivePreview();
    };
  }

  function composeMarked(p, h, t) {
    p = p.trim(); h = h.trim(); t = t.trim();
    if (!p || !h || !t || h === t) return null;
    let hi = p.indexOf(h), ti = p.indexOf(t);
    if (hi < 0 || ti < 0) return null;
    if (!(hi + h.length <= ti || ti + t.length <= hi)) return null;
    return [{ s: hi, e: hi + h.length, r: `[[ ${h} ]]` }, { s: ti, e: ti + t.length, r: `<< ${t} >>` }]
      .sort((a, b) => b.s - a.s).reduce((acc, it) => acc.slice(0, it.s) + it.r + acc.slice(it.e), p);
  }

  function updateLivePreview() {
    const mk = composeMarked($("#plain-sent-input").value, $("#head-ent-input").value, $("#tail-ent-input").value);
    if (mk) { $("#live-marked-preview").innerHTML = highlightMarkedTextHtml(mk); }
    else { $("#live-marked-preview").innerHTML = `<span style="color:#b45309;">请确保 A / B 两个词原样出现在原句中且不重叠。</span>`; }
  }

  async function runExtract(sim = false) {
    const body = state.extractMode === "visual"
      ? { sentence: $("#plain-sent-input").value, head: $("#head-ent-input").value, tail: $("#tail-ent-input").value, simulate_hallucination: sim }
      : { sentence: $("#raw-sent-input").value, simulate_hallucination: sim };
    const resp = await fetch("/api/extract", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    const d = await resp.json();
    const verdict = $("#ext-verdict");
    if (d.error && !d.audit) {
      verdict.className = "verdict-badge bad"; verdict.textContent = "输入有误";
      $("#ext-triple-visual").innerHTML = `<span style="color:#b91c1c;">${esc(d.error)}</span>`;
      $("#ext-checks").innerHTML = "";
      $("#ext-plain-sentence").classList.add("hidden");
      state.lastExtractJson = "";
      $("#ext-json").textContent = "";
      return;
    }
    verdict.className = `verdict-badge ${d.ok ? "ok" : "bad"}`;
    verdict.textContent = d.ok ? "✓ 三道质检全过" : "✕ 质检拦截异常";
    $("#ext-engine-meta").textContent = `${d.engine_used || "离线"} · ${d.ms ?? "--"} ms`;
    if (Array.isArray(d.triples)) {
      const list = $("#ext-triple-visual");
      list.replaceChildren();
      $("#ext-plain-sentence").classList.add("hidden");
      if (d.ok && d.triples.length) {
        const table = document.createElement("table");
        const header = table.createTHead().insertRow();
        for (const label of ["头实体", "关系", "尾实体"]) {
          const cell = document.createElement("th");
          cell.scope = "col";
          cell.textContent = label;
          header.append(cell);
        }
        const body = table.createTBody();
        for (const triple of d.triples) {
          const row = body.insertRow();
          for (const value of [triple.head, triple.relation, triple.tail]) row.insertCell().textContent = value;
        }
        list.append(table);
      } else {
        list.textContent = d.ok ? "该片段没有抽取到目标关系。" : "本次抽取未通过核验。";
      }
    } else if (d.result?.head && d.result?.tail) {
      const rm = relMeta(d.result.relation);
      $("#ext-triple-visual").innerHTML = `<span class="tv-node head">${esc(d.result.head)}</span><span class="tv-arrow">${relBadgeHtml(d.result.relation, state.relMap[d.result.relation] ? "both" : "en")}<span class="mono">──────▶</span></span><span class="tv-node tail">${esc(d.result.tail)}</span>`;
      const ps = $("#ext-plain-sentence"); ps.classList.remove("hidden");
      ps.innerHTML = d.ok
        ? `<strong>大白话解读：</strong><span class="ent-head-txt">${esc(d.result.head)}</span> 与 <span class="ent-tail-txt">${esc(d.result.tail)}</span> 是<strong>「${esc(rm.zh_full || rm.zh)}」</strong>关系，且两词与原文一字不差。`
        : `<strong style="color:#b91c1c;">护栏已拦截：</strong>下方标红关未通过；在 LangGraph 自动流程中会退回重试。`;
    }
    const ch = d.audit?.checks || {};
    $("#ext-checks").innerHTML = ["json_schema", "relation_enum", "entity_grounding"].map((k) => ch[k] ? `<div class="check-row ${ch[k].ok ? "ok" : "bad"}"><span class="${ch[k].ok ? "gate-ok" : "gate-bad"}">${ch[k].ok ? "✓" : "✕"}</span><div><div class="check-title">${esc(ch[k].label)}</div><div class="check-detail">${esc(ch[k].detail)}</div></div></div>` : "").join("");
    state.lastExtractJson = Array.isArray(d.triples)
      ? (d.ok ? JSON.stringify({ triples: d.triples }, null, 2) : String(d.audit?.raw || ""))
      : (d.result ? JSON.stringify(d.result, null, 2) : String(d.raw || ""));
    $("#ext-json").textContent = state.lastExtractJson;
  }

  // ==================== VIEW 5: TECH & BENCHMARKS (D1 EDITORIAL BLUEPRINT) ====================
  const CHART_FONT = '"Noto Sans SC", "Inter", "PingFang SC", "Microsoft YaHei UI", sans-serif';
  const CHART_MONO = '"Cascadia Code", "JetBrains Mono", "Consolas", ui-monospace, monospace';
  const ACC_SERIES = [
    { key: "macro_f1", label: "7类综合分 (Macro-F1)", color: "#1e4388", fill: "rgba(30, 67, 136, 0.16)" },
    { key: "strict_e2e", label: "三项全对 (Strict E2E)", color: "#047857", fill: "rgba(4, 120, 87, 0.15)" },
    { key: "relation_acc", label: "关系猜对率 (Acc)", color: "#475569", fill: "rgba(71, 85, 105, 0.14)" },
    { key: "entity_exact", label: "不改词率 (Entity Exact)", color: "#0f6a72", fill: "rgba(15, 106, 114, 0.14)" },
    { key: "strict_json", label: "格式规范 (JSON)", color: "#94a3b8", fill: "rgba(148, 163, 184, 0.14)" },
  ];

  function renderTechStatic() {
    $("#glossary-grid").innerHTML = (state.bench.glossary || []).map((g) => `<div class="glossary-card"><div class="glossary-head"><span class="glossary-term">${esc(g.term)}</span><span class="glossary-en">${esc(g.en)}</span></div><div class="glossary-plain">${esc(g.plain)}</div></div>`).join("");
    renderPerspective("overview");
    $("#overview-relations").innerHTML = state.bench.relations.map((r) => `<div class="rel-guide-card"><div class="rel-guide-top">${relBadgeHtml(r.code, "zh")}<span class="mono muted-text" style="font-size:11px;">${esc(r.code)}</span></div><div class="rel-desc"><strong>${esc(r.zh_full || r.zh)}：</strong>${esc(r.desc)}</div><div class="rel-example">例：${esc(r.example_head)} → ${esc(r.example_tail)}</div></div>`).join("");

    const tog = $("#acc-metric-toggles");
    tog.innerHTML = ACC_SERIES.map((s) => `<button class="series-toggle ${state.accMetrics.has(s.key) ? "" : "off"}" data-key="${s.key}" type="button"><span class="series-swatch" style="background:${s.color}"></span><span>${esc(s.label)}</span></button>`).join("");
    tog.onclick = (e) => {
      const b = e.target.closest(".series-toggle"); if (!b) return;
      const k = b.dataset.key;
      if (state.accMetrics.has(k) && state.accMetrics.size > 1) state.accMetrics.delete(k); else state.accMetrics.add(k);
      b.classList.toggle("off", !state.accMetrics.has(k));
      renderAccChart();
    };
    $("#serving-metric-seg").onclick = (e) => {
      const b = e.target.closest(".mini-seg-btn"); if (!b) return;
      state.servingMetric = b.dataset.metric;
      $$("#serving-metric-seg .mini-seg-btn").forEach((x) => x.classList.toggle("active", x.dataset.metric === state.servingMetric));
      renderServingChart();
    };

    $("#tbl-acc-body").innerHTML = state.bench.accuracy.map((r) => `<tr class="${r.id === "vllm_fp8" ? "row-best" : ""}"><td><strong>${esc(r.label)}</strong></td><td class="mono">${esc(r.engine)}</td><td class="num">${r.strict_json.toFixed(2)}%</td><td class="num">${r.entity_exact.toFixed(2)}%</td><td class="num">${r.relation_acc.toFixed(2)}%</td><td class="num"><strong>${r.macro_f1.toFixed(2)}%</strong></td><td class="num"><strong>${r.strict_e2e.toFixed(2)}%</strong></td><td class="num">${r.eval_time_s.toFixed(1)} 秒</td><td class="wrap">${esc(r.note)}</td></tr>`).join("");
    $("#tbl-serving-body").innerHTML = state.bench.serving.map((r) => `<tr class="${r.code === "vLLM FP8" && r.concurrency === 32 ? "row-best" : ""}"><td><strong>${esc(r.engine)}</strong></td><td class="num">${r.concurrency} 人</td><td class="num"><strong>${r.throughput.toLocaleString("en-US", { minimumFractionDigits: 1, maximumFractionDigits: 1 })}</strong></td><td class="num">${r.ttft_ms.toFixed(1)}</td><td class="num">${r.tpot_ms.toFixed(1)}</td><td class="num">${r.p99_s.toFixed(2)}</td><td class="num">${r.speedup.toFixed(2)}×</td><td><span class="${r.p99_s <= 2.0 ? "sla-ok" : "sla-miss"}">${r.p99_s <= 2.0 ? "✓ 达标" : ">2s"}</span></td></tr>`).join("");
    if ($("#tbl-stage4-body") && Array.isArray(state.bench.stage4_multitask)) {
      $("#tbl-stage4-body").innerHTML = state.bench.stage4_multitask.map((r) => `<tr class="${r.best_col === "grpo" ? "row-best" : ""}"><td><strong>${esc(r.metric)}</strong></td><td class="num">${r.count}</td><td class="num">${esc(r.base)}</td><td class="num">${r.best_col === "sft" ? `<strong>${esc(r.sft)}</strong>` : esc(r.sft)}</td><td class="num">${r.best_col === "dpo" ? `<strong>${esc(r.dpo)}</strong>` : esc(r.dpo)}</td><td class="num">${r.best_col === "grpo" ? `<strong>${esc(r.grpo)}</strong>` : esc(r.grpo)}</td><td class="wrap">${esc(r.note)}</td></tr>`).join("");
    }
    if ($("#tbl-rag-body") && Array.isArray(state.bench.rag_ablation)) {
      $("#tbl-rag-body").innerHTML = state.bench.rag_ablation.map((r) => `<tr class="${r.best ? "row-best" : ""}"><td><strong>${esc(r.label)}</strong></td><td class="num"><strong>${r.recall_at_1.toFixed(2)}%</strong></td><td class="num">${r.recall_at_3.toFixed(2)}%</td><td class="num">${r.recall_at_5.toFixed(2)}%</td><td class="num"><strong>${r.mrr_at_5.toFixed(2)}%</strong></td><td class="num">${r.section_disambig_r1.toFixed(2)}%</td><td class="num">${r.latency_ms.toFixed(2)} ms</td><td class="wrap">${esc(r.note)}</td></tr>`).join("");
    }
    if ($("#tbl-agentbench-body") && Array.isArray(state.bench.agent_bench)) {
      $("#tbl-agentbench-body").innerHTML = state.bench.agent_bench.map((r) => `<tr class="${r.best ? "row-best" : ""}"><td><strong>${esc(r.model)}</strong></td><td class="mono">${esc(r.protocol)}</td><td class="num">${r.task_success.toFixed(2)}%</td><td class="num">${r.tool_f1.toFixed(2)}%</td><td class="num"><strong>${r.multi_hop.toFixed(2)}%</strong></td><td class="num">${r.coref_acc.toFixed(2)}%</td><td class="num"><strong>${r.trap_abstain.toFixed(2)}%</strong></td><td class="num">${r.numeric_grounding.toFixed(2)}%</td><td class="wrap">${esc(r.note)}</td></tr>`).join("");
    }

    const m = state.bench.memory, tot = m.gpu_total_gib;
    const vx = (g) => 86 + (g / tot) * 448;
    const bf16W = vx(m.bf16_weights_gib) - 86;
    const fp8W = vx(m.fp8_weights_gib) - 86;
    const kvW = vx(m.fp8_weights_gib + m.fp8_kv_cache_gib) - vx(m.fp8_weights_gib);
    const savedGib = (m.bf16_weights_gib - m.fp8_weights_gib).toFixed(2);
    const rulerTicks = [0, 6, 12, 18, 24]
      .map((g) => {
        const x = vx(g).toFixed(1);
        return `<line x1="${x}" y1="22" x2="${x}" y2="128" stroke="${g === 0 ? "rgba(15,23,42,0.22)" : "rgba(15,23,42,0.07)"}" stroke-width="1"/>`
          + `<text x="${x}" y="144" text-anchor="middle" font-size="9.6" fill="#667085" font-family="Cascadia Code, Consolas, monospace">${g} GiB</text>`;
      })
      .join("");
    const xSaveL = vx(m.fp8_weights_gib).toFixed(1);
    const xSaveR = vx(m.bf16_weights_gib).toFixed(1);
    const xSaveM = ((vx(m.fp8_weights_gib) + vx(m.bf16_weights_gib)) / 2).toFixed(1);
    $("#chart-vram-wrap").innerHTML = `
      <svg class="vram-svg" viewBox="0 0 560 162" role="img" aria-label="RTX 4090 24 GiB 显存对比标尺：BF16 权重 ${m.bf16_weights_gib} GiB，FP8 权重 ${m.fp8_weights_gib} GiB，并发缓存 ${m.fp8_kv_cache_gib} GiB">
        ${rulerTicks}
        <text x="76" y="47" text-anchor="end" font-size="11.2" font-weight="500" fill="#475569">BF16 压缩前</text>
        <rect x="86" y="30" width="448" height="26" rx="3" fill="#f8fafc" stroke="#e1e5ec" stroke-width="1"/>
        <rect x="86" y="30" width="${bf16W.toFixed(1)}" height="26" rx="3" fill="#ffffff"/>
        <rect x="86" y="30" width="${bf16W.toFixed(1)}" height="26" rx="3" fill="rgba(100, 116, 139, 0.14)" stroke="#94a3b8" stroke-width="1.15"/>
        <text x="${(86 + bf16W / 2).toFixed(1)}" y="46.5" text-anchor="middle" font-size="10.2" font-weight="600" fill="#334155" font-family="Cascadia Code, Consolas, monospace">模型权重 ${m.bf16_weights_gib} GiB</text>
        <text x="${(86 + bf16W + (448 - bf16W) / 2).toFixed(1)}" y="46.5" text-anchor="middle" font-size="9.6" fill="#667085">可用缓存受限</text>

        <!-- Dashed dimension callout for saved weight memory -->
        <line x1="${xSaveL}" y1="59" x2="${xSaveL}" y2="85" stroke="#1e4388" stroke-width="1" stroke-dasharray="3,2"/>
        <line x1="${xSaveR}" y1="59" x2="${xSaveR}" y2="75" stroke="#1e4388" stroke-width="1" stroke-dasharray="3,2"/>
        <line x1="${xSaveL}" y1="71" x2="${xSaveR}" y2="71" stroke="#1e4388" stroke-width="1"/>
        <rect x="${(Number(xSaveM) - 52).toFixed(1)}" y="61" width="104" height="18" rx="3" fill="#ffffff"/>
        <text x="${xSaveM}" y="73.5" text-anchor="middle" font-size="9.4" font-weight="700" fill="#1e4388" font-family="Cascadia Code, Consolas, monospace">省 ${savedGib}G (−${m.weight_saving_pct}%)</text>

        <text x="76" y="106" text-anchor="end" font-size="11.2" font-weight="700" fill="#0f172a">FP8 压缩后</text>
        <rect x="86" y="89" width="448" height="26" rx="3" fill="#f8fafc" stroke="#e1e5ec" stroke-width="1"/>
        <rect x="86" y="89" width="${fp8W.toFixed(1)}" height="26" rx="3" fill="#ffffff"/>
        <rect x="86" y="89" width="${fp8W.toFixed(1)}" height="26" rx="3" fill="rgba(30, 67, 136, 0.12)" stroke="#1e4388" stroke-width="1.45"/>
        <text x="${(86 + fp8W / 2).toFixed(1)}" y="105.5" text-anchor="middle" font-size="10" font-weight="700" fill="#1e4388" font-family="Cascadia Code, Consolas, monospace">权重 ${m.fp8_weights_gib} GiB</text>
        <rect x="${(vx(m.fp8_weights_gib) + 2).toFixed(1)}" y="89" width="${(kvW - 2).toFixed(1)}" height="26" rx="3" fill="#ffffff"/>
        <rect x="${(vx(m.fp8_weights_gib) + 2).toFixed(1)}" y="89" width="${(kvW - 2).toFixed(1)}" height="26" rx="3" fill="rgba(4, 120, 87, 0.13)" stroke="#047857" stroke-width="1.45"/>
        <text x="${(vx(m.fp8_weights_gib) + kvW / 2 + 1).toFixed(1)}" y="105.5" text-anchor="middle" font-size="10" font-weight="700" fill="#047857" font-family="Cascadia Code, Consolas, monospace">并发 KV Cache ${m.fp8_kv_cache_gib} GiB</text>
      </svg>
      <div class="vram-summary-box"><strong>一句话看懂：</strong>模型从 16 位压成 8 位少占 <strong>${savedGib} GiB 显存（省 ${m.weight_saving_pct}%）</strong>，腾出 <strong>${m.fp8_kv_cache_gib} GiB</strong> 给更多人同时排队提问，且 974 题实测完全没掉分（82.97%）。</div>`;

    $("#lessons-grid").innerHTML = state.bench.lessons.map((l) => `<div class="lesson-card"><span class="lesson-tag">${esc(l.tag)}</span><h4>${esc(l.title)}</h4><p>${esc(l.detail)}</p></div>`).join("");

    // SciERC presets & single-extract examples
    const pWrap = $("#preset-chips");
    pWrap.innerHTML = state.bench.preset_queries.map((p, i) => `<button class="chip ${i === 0 ? "active" : ""}" data-q="${esc(p.query)}" type="button">${esc(p.label)} <span class="chip-tag">${esc(p.tag)}</span></button>`).join("");
    pWrap.onclick = (e) => { const b = e.target.closest(".chip"); if (!b) return; $$("#preset-chips .chip").forEach((c) => c.classList.remove("active")); b.classList.add("active"); $("#query-input").value = b.dataset.q; runSciErcAgent(); };

    const eWrap = $("#extract-examples");
    eWrap.innerHTML = state.bench.extraction_examples.map((ex, i) => `<button class="chip ${i === 0 ? "active" : ""}" data-i="${i}" type="button">${esc(ex.label)} <span class="chip-tag">${esc(ex.expected_zh)}</span></button>`).join("");
    eWrap.onclick = (e) => {
      const b = e.target.closest(".chip");
      if (!b) return;
      $$("#extract-examples .chip").forEach((c) => c.classList.remove("active"));
      b.classList.add("active");
      const ex = state.bench.extraction_examples[Number(b.dataset.i)];
      $("#plain-sent-input").value = ex.plain;
      $("#raw-sent-input").value = ex.plain;
      $("#head-ent-input").value = ex.head;
      $("#tail-ent-input").value = ex.tail;
      renderSuggestChips();
      updateLivePreview();
      runExtract(false);
    };

    $("#base-vs-sft-grid").innerHTML = state.bench.base_vs_sft.map((c) => `<div class="case-card"><div class="case-title">${esc(c.title)}</div><div class="case-sent">${highlightMarkedTextHtml(c.sentence)}</div><div class="case-col bad"><div class="case-col-tag">✕ 未训练原版失误</div><div class="case-code">${esc(c.base_pred)}</div><div>${esc(c.base_issue)}</div></div><div class="case-col good"><div class="case-col-tag">✓ 专项训练后</div><div class="case-code">${esc(c.sft_pred)}</div><div>${esc(c.sft_note)}</div></div></div>`).join("");
  }

  function renderPerspective(roleKey) {
    state.activeRole = roleKey;
    const p = state.bench.perspectives[roleKey] || state.bench.perspectives.overview;
    $$("#perspective-switcher .seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.role === roleKey));
    $("#perspective-subtitle").textContent = p.subtitle;
    const box = $("#overview-kpis");
    box.innerHTML = p.kpis.map((k) => `<div class="kpi-card"><div class="kpi-head-row"><span class="kpi-label">${esc(k.label)}</span>${k.term ? `<span class="kpi-term-tag" data-tip="${esc(k.tip || k.label)}">${esc(k.term)} ?</span>` : ""}</div><div class="kpi-val-row"><span class="kpi-val ${esc(k.tone || "")}">${esc(k.value)}</span>${k.unit ? `<span class="kpi-unit">${esc(k.unit)}</span>` : ""}</div><div class="kpi-delta">${esc(k.delta)}</div></div>`).join("");
    bindDynamicTips(box);
    const fs = new Set(p.focus_stages || []);
    $$("#arch-flow .arch-node").forEach((n) => n.classList.toggle("focus", fs.has(Number(n.dataset.stage))));
    $("#perspective-highlights").innerHTML = p.highlights.map((l) => `<li>${esc(l)}</li>`).join("");
  }

  function renderAllBenchCharts() { renderAccChart(); renderEvalTimeChart(); renderServingChart(); }

  function renderAccChart() {
    const wrap = $("#chart-acc-wrap"); wrap.innerHTML = "";
    const W = 560, H = 285, pad = { l: 44, r: 14, t: 24, b: 38 }, cw = W - pad.l - pad.r, ch = H - pad.t - pad.b;
    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}` });
    const rows = state.bench.accuracy, active = ACC_SERIES.filter((s) => state.accMetrics.has(s.key));
    [0, 25, 50, 75, 100].forEach((v) => {
      const y = pad.t + ch - (v / 100) * ch;
      svg.appendChild(svgEl("line", { x1: pad.l, y1: y, x2: W - pad.r, y2: y, stroke: v === 0 ? "rgba(15,23,42,0.24)" : "rgba(15,23,42,0.07)", "stroke-width": v === 0 ? 1 : 0.85 }));
      svg.appendChild(svgEl("text", { x: pad.l - 8, y: y + 3.4, "text-anchor": "end", "font-size": 9.8, fill: "#667085", "font-family": CHART_MONO }, `${v}%`));
    });
    const gw = cw / rows.length, gap = 4, bw = Math.min(26, (gw - 22 - (active.length - 1) * gap) / active.length);
    const tbw = active.length * bw + (active.length - 1) * gap;
    rows.forEach((r, gi) => {
      const gx = pad.l + gi * gw + (gw - tbw) / 2;
      const isBest = r.id === "vllm_fp8";
      if (isBest) {
        svg.appendChild(svgEl("rect", { x: pad.l + gi * gw + 4, y: pad.t - 8, width: gw - 8, height: ch + 8, rx: 5, fill: "rgba(30, 67, 136, 0.038)" }));
      }
      active.forEach((s, si) => {
        const v = r[s.key], bh = Math.max(2, (v / 100) * ch), bx = gx + si * (bw + gap), by = pad.t + ch - bh;
        svg.appendChild(svgEl("rect", { x: bx, y: by, width: bw, height: bh, rx: 2.5, fill: "#ffffff" }));
        const rect = svgEl("rect", { x: bx, y: by, width: bw, height: bh, rx: 2.5, fill: s.fill, stroke: s.color, "stroke-width": isBest ? 1.45 : 1.1, style: "cursor:pointer;" });
        rect.onmouseenter = (e) => showTooltip(e, `<strong>${esc(r.label)}</strong><br/>${esc(s.label)}: <strong>${v.toFixed(2)}%</strong>`);
        rect.onmousemove = moveTooltip; rect.onmouseleave = hideTooltip;
        svg.appendChild(rect);
        if (active.length <= 3) svg.appendChild(svgEl("text", { x: bx + bw / 2, y: by - 4.5, "text-anchor": "middle", "font-size": 8.6, "font-weight": isBest ? 700 : 500, fill: isBest ? s.color : "#475569", "font-family": CHART_MONO }, v.toFixed(1)));
      });
      svg.appendChild(svgEl("text", { x: pad.l + gi * gw + gw / 2, y: H - 13, "text-anchor": "middle", "font-size": 10.8, "font-weight": isBest ? 700 : 500, fill: isBest ? "#1e4388" : "#475569", "font-family": CHART_FONT }, r.short));
    });
    wrap.appendChild(svg);
  }

  function renderEvalTimeChart() {
    const wrap = $("#chart-time-wrap"); wrap.innerHTML = "";
    const W = 560, H = 300, pad = { l: 96, r: 108, t: 18, b: 34 }, cw = W - pad.l - pad.r, ch = H - pad.t - pad.b;
    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}` });
    [0, 50, 100, 150, 200].forEach((v) => {
      const x = pad.l + (v / 200) * cw;
      svg.appendChild(svgEl("line", { x1: x, y1: pad.t, x2: x, y2: H - pad.b, stroke: v === 0 ? "rgba(15,23,42,0.24)" : "rgba(15,23,42,0.07)", "stroke-width": v === 0 ? 1 : 0.85 }));
      svg.appendChild(svgEl("text", { x, y: H - 12, "text-anchor": "middle", "font-size": 9.8, fill: "#667085", "font-family": CHART_MONO }, `${v}s`));
    });
    const tags = { base: "基准 1.0×", lora_r8: "外挂慢 1.40×", lora_r16: "外挂慢 1.97×", sft_dpo: "外挂慢 1.74×", vllm_fp8: "快 12.6× ✓" };
    const rs = ch / state.bench.accuracy.length;
    const bh = Math.min(28, Math.max(19, rs * 0.56));
    state.bench.accuracy.forEach((r, i) => {
      const isFocal = r.id === "vllm_fp8";
      const cy = pad.t + i * rs + rs / 2, bw = Math.max(5, (r.eval_time_s / 200) * cw);
      const fill = isFocal ? "rgba(4, 120, 87, 0.14)" : "rgba(100, 116, 139, 0.13)";
      const stroke = isFocal ? "#047857" : "#94a3b8";
      svg.appendChild(svgEl("text", { x: pad.l - 10, y: cy + 3.8, "text-anchor": "end", "font-size": 11.2, "font-weight": isFocal ? 700 : 500, fill: isFocal ? "#0f172a" : "#475569", "font-family": CHART_FONT }, r.short));
      svg.appendChild(svgEl("rect", { x: pad.l, y: cy - bh / 2, width: bw, height: bh, rx: 3, fill: "#ffffff" }));
      const rect = svgEl("rect", { x: pad.l, y: cy - bh / 2, width: bw, height: bh, rx: 3, fill, stroke, "stroke-width": isFocal ? 1.55 : 1.05, style: "cursor:pointer;" });
      rect.onmouseenter = (e) => showTooltip(e, `<strong>${esc(r.label)}</strong><br/>974 句总耗时：<strong>${r.eval_time_s.toFixed(1)} 秒</strong>`);
      rect.onmousemove = moveTooltip; rect.onmouseleave = hideTooltip;
      svg.appendChild(rect);
      svg.appendChild(svgEl("text", { x: pad.l + bw + 9, y: cy - 0.8, "font-size": 11, "font-weight": isFocal ? 700 : 600, fill: isFocal ? "#047857" : "#334155", "font-family": CHART_MONO }, `${r.eval_time_s.toFixed(1)}s`));
      svg.appendChild(svgEl("text", { x: pad.l + bw + 9, y: cy + 11.4, "font-size": 9.5, fill: isFocal ? "#047857" : "#667085", "font-family": CHART_FONT }, tags[r.id] || ""));
    });
    wrap.appendChild(svg);
  }

  function renderServingChart() {
    const mm = {
      throughput: { title: "1~32 人同时提问：总输出速度对比 (tok/s)", max: 2600, ticks: [0, 650, 1300, 1950, 2600], sla: null, area: true },
      p99_s: { title: "99% 用户等待时间对比 (秒 · 越低越好)", max: 4.2, ticks: [0, 1, 2, 3, 4], sla: 2.0, area: false },
      ttft_ms: { title: "首字等待时间 (TTFT 毫秒 · 越低越好)", max: 220, ticks: [0, 50, 100, 150, 200], sla: null, area: false },
      tpot_ms: { title: "每字生成间隔 (TPOT 毫秒 · 越低越好)", max: 32, ticks: [0, 8, 16, 24, 32], sla: null, area: false },
    };
    const key = state.servingMetric, cfg = mm[key];
    $("#serving-chart-title").textContent = cfg.title;
    const wrap = $("#chart-serving-wrap"); wrap.innerHTML = "";
    const W = 560, H = 290, pad = { l: 48, r: 92, t: 24, b: 36 }, cw = W - pad.l - pad.r, ch = H - pad.t - pad.b;
    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}` });
    const concs = [1, 8, 16, 32];
    const xOf = (c) => pad.l + (concs.indexOf(c) / 3) * cw, yOf = (v) => pad.t + ch - (v / cfg.max) * ch;
    const fmtVal = (v) => (key === "throughput" ? v.toLocaleString("en-US", { minimumFractionDigits: 1, maximumFractionDigits: 1 }) : key === "p99_s" ? `${v.toFixed(2)}s` : `${v.toFixed(1)}ms`);

    cfg.ticks.forEach((tv) => {
      const y = yOf(tv);
      svg.appendChild(svgEl("line", { x1: pad.l, y1: y, x2: W - pad.r, y2: y, stroke: tv === 0 ? "rgba(15,23,42,0.24)" : "rgba(15,23,42,0.07)", "stroke-width": tv === 0 ? 1 : 0.85 }));
      svg.appendChild(svgEl("text", { x: pad.l - 8, y: y + 3.4, "text-anchor": "end", "font-size": 9.8, fill: "#667085", "font-family": CHART_MONO }, String(tv)));
    });
    concs.forEach((c) => svg.appendChild(svgEl("text", { x: xOf(c), y: H - 12, "text-anchor": "middle", "font-size": 10.6, fill: "#475569", "font-family": CHART_FONT }, `${c} 人`)));

    if (cfg.sla !== null) {
      const sy = yOf(cfg.sla);
      svg.appendChild(svgEl("line", { x1: pad.l, y1: sy, x2: W - pad.r, y2: sy, stroke: "#b45309", "stroke-width": 1.25, "stroke-dasharray": "5 3" }));
      svg.appendChild(svgEl("rect", { x: pad.l + 6, y: sy - 16, width: 112, height: 14, rx: 2, fill: "#ffffff" }));
      svg.appendChild(svgEl("text", { x: pad.l + 10, y: sy - 5.5, "font-size": 9.5, "font-weight": 600, fill: "#b45309", "font-family": CHART_FONT }, "2.0s 流畅线 (SLA)"));
    }

    const sdefs = [
      { code: "vLLM BF16", short: "vLLM BF16", label: "原精度加速版 (BF16)", color: "#64748b", width: 1.5, focal: false },
      { code: "vLLM FP8", short: "vLLM FP8", label: "瘦身高速版 (FP8)", color: "#1e4388", width: 2.15, focal: true },
    ];
    const endLabels = [];
    for (const sd of sdefs) {
      const pts = state.bench.serving.filter((r) => r.code === sd.code).sort((a, b) => a.concurrency - b.concurrency);
      if (pts.length > 1) {
        const polyPts = pts.map((p) => `${xOf(p.concurrency).toFixed(1)},${yOf(p[key]).toFixed(1)}`).join(" ");
        if (sd.focal && cfg.area) {
          svg.appendChild(svgEl("polygon", { points: `${xOf(pts[0].concurrency).toFixed(1)},${yOf(0).toFixed(1)} ${polyPts} ${xOf(pts[pts.length - 1].concurrency).toFixed(1)},${yOf(0).toFixed(1)}`, fill: "rgba(30, 67, 136, 0.075)" }));
        }
        svg.appendChild(svgEl("polyline", { points: polyPts, fill: "none", stroke: sd.color, "stroke-width": sd.width, "stroke-linejoin": "round", "stroke-linecap": "round" }));
      }
      pts.forEach((p) => {
        const cx = xOf(p.concurrency), cy = yOf(p[key]);
        if (sd.focal) {
          svg.appendChild(svgEl("circle", { cx, cy, r: 3.6, fill: sd.color, stroke: "#ffffff", "stroke-width": 1.2 }));
        }
        const hit = svgEl("circle", { cx, cy, r: 9.5, fill: "transparent", style: "cursor:pointer;" });
        hit.onmouseenter = (e) => showTooltip(e, `<strong>${esc(sd.label)}</strong>（${p.concurrency} 人）<br/>总速度：${p.throughput.toFixed(1)} tok/s · 首字：${p.ttft_ms.toFixed(1)} ms<br/>每字：${p.tpot_ms.toFixed(1)} ms · P99：${p.p99_s.toFixed(2)}s`);
        hit.onmousemove = moveTooltip; hit.onmouseleave = hideTooltip;
        svg.appendChild(hit);
      });
      const last = pts[pts.length - 1];
      if (last) endLabels.push({ y: yOf(last[key]), val: fmtVal(last[key]), sd });
    }
    // Separate direct right-end labels vertically when values sit close together (e.g. TTFT)
    endLabels.sort((a, b) => a.y - b.y);
    if (endLabels.length === 2 && endLabels[1].y - endLabels[0].y < 28) {
      const mid = (endLabels[0].y + endLabels[1].y) / 2;
      endLabels[0].y = Math.max(pad.t + 6, mid - 15);
      endLabels[1].y = Math.min(pad.t + ch - 10, mid + 15);
    }
    const lx = xOf(32) + 9;
    endLabels.forEach((el) => {
      svg.appendChild(svgEl("text", { x: lx, y: el.y, "font-size": 10.6, "font-weight": el.sd.focal ? 700 : 600, fill: el.sd.color, "font-family": CHART_MONO }, el.val));
      svg.appendChild(svgEl("text", { x: lx, y: el.y + 12, "font-size": 9.4, fill: el.sd.focal ? "#334155" : "#667085", "font-family": CHART_FONT }, el.sd.short));
    });

    // Baseline 1-concurrency Transformers marker with halo-masked non-overlapping label
    const basePt = state.bench.serving.find((r) => r.code === "Transformers BF16");
    if (basePt) {
      const bx = xOf(basePt.concurrency), by = yOf(basePt[key]);
      const baseText = `默认 ${fmtVal(basePt[key])}`;
      const placeAbove = key === "throughput" ? false : true;
      const ty = key === "throughput" ? pad.t + 10 : Math.max(pad.t + 8, by - 9);
      const tx = key === "throughput" ? pad.l + 8 : bx + 8;
      if (key === "throughput") {
        // Subtle dashed leader up to avoid colliding with dense origin lines
        svg.appendChild(svgEl("circle", { cx: bx, cy: by, r: 3.4, fill: "#ffffff", stroke: "#64748b", "stroke-width": 1.6 }));
        svg.appendChild(svgEl("circle", { cx: tx + 3, cy: ty - 3.5, r: 3, fill: "#ffffff", stroke: "#64748b", "stroke-width": 1.4 }));
        svg.appendChild(svgEl("text", { x: tx + 10, y: ty, "font-size": 9.4, fill: "#667085", "font-family": CHART_FONT }, `默认方式 (1 人)：${fmtVal(basePt[key])} tok/s`));
      } else {
        svg.appendChild(svgEl("circle", { cx: bx, cy: by, r: 3.6, fill: "#ffffff", stroke: "#b91c1c", "stroke-width": 1.7 }));
        svg.appendChild(svgEl("rect", { x: tx - 2, y: (placeAbove ? ty : by + 13) - 10, width: baseText.length * 6.5 + 10, height: 13, rx: 2, fill: "#ffffff" }));
        svg.appendChild(svgEl("text", { x: tx, y: placeAbove ? ty : by + 13, "font-size": 9.4, "font-weight": 600, fill: "#b91c1c", "font-family": CHART_FONT }, baseText));
      }
      const bHit = svgEl("circle", { cx: bx, cy: by, r: 10, fill: "transparent", style: "cursor:pointer;" });
      bHit.onmouseenter = (e) => showTooltip(e, `<strong>默认方式 (Transformers BF16 · 1 人)</strong><br/>总速度：${basePt.throughput.toFixed(1)} tok/s · P99：${basePt.p99_s.toFixed(2)}s`);
      bHit.onmousemove = moveTooltip; bHit.onmouseleave = hideTooltip;
      svg.appendChild(bHit);
    }
    wrap.appendChild(svg);
  }

  function hideCitePreview() {
    const pop = $("#cite-preview-pop");
    if (pop) pop.classList.add("hidden");
  }

  function showCitePreview(chipEl) {
    const pop = $("#cite-preview-pop");
    if (!pop || !chipEl) return;
    const citeNum = Number(chipEl.dataset.cite);
    if (!Number.isFinite(citeNum) || citeNum < 1) return;
    const msgEl = chipEl.closest(".chat-msg[data-mi]");
    const msgEvs = msgEl ? state.chatMessages[Number(msgEl.dataset.mi)]?.evidences || [] : [];
    const ev = msgEvs.find((x) => Number(x.cite) === citeNum) || (state.chatActiveEvidences || []).find((x) => Number(x.cite) === citeNum);
    const scopePapers = getSelectedPapers();
    const paper = (ev?.paper_id && state.papers.find((p) => p.id === ev.paper_id)) || scopePapers[citeNum - 1] || state.papers[citeNum - 1];
    if (!ev && !paper) return;
    const title = paper?.title_zh || paper?.title || ev?.title || `文献 [${citeNum}]`;
    const venue = paper ? formatVenueYear(paper.venue, paper.year) : "";
    const snippet = String(ev?.text || paper?.zh_summary || paper?.problem || "").replace(/\s+/g, " ").trim();
    pop.innerHTML = `
      <div class="cpp-head"><span class="mono">[${citeNum}]</span>${venue ? `<span class="cpp-venue">${esc(venue)}</span>` : ""}</div>
      <div class="cpp-title">${esc(title)}</div>
      ${snippet ? `<div class="cpp-body">${esc(snippet.slice(0, 170))}${snippet.length > 170 ? "…" : ""}</div>` : ""}
      <div class="cpp-hint">点击定位对应论文</div>`;
    pop.classList.remove("hidden");
    const r = chipEl.getBoundingClientRect();
    const pw = pop.offsetWidth || 300;
    const ph = pop.offsetHeight || 110;
    const left = Math.max(12, Math.min(window.innerWidth - pw - 12, r.left + r.width / 2 - pw / 2));
    const top = r.top - ph - 8 >= 12 ? r.top - ph - 8 : Math.min(window.innerHeight - ph - 12, r.bottom + 8);
    pop.style.left = `${Math.round(left)}px`;
    pop.style.top = `${Math.round(top)}px`;
  }

  // -------------------- Event Bindings & Bootstrap --------------------
  function bindEvents() {
    const brandBtn = $("#brand-home");
    if (brandBtn) {
      brandBtn.onclick = (e) => {
        e.preventDefault();
        switchView("home", true);
      };
    }
    const navTabsEl = $(".topbar .nav-tabs");
    if (navTabsEl) {
      navTabsEl.addEventListener("click", (e) => {
        const btn = e.target.closest(".nav-tab[data-view]");
        if (!btn) return;
        e.preventDefault();
        switchView(btn.dataset.view, true);
      });
    }
    const syncViewFromHash = () => {
      switchView(parseHashView(), false);
    };
    window.addEventListener("hashchange", syncViewFromHash);
    window.addEventListener("popstate", syncViewFromHash);
    const mNavBtn = $("#btn-mobile-nav");
    const mNavPop = $("#mobile-nav-pop");
    if (mNavBtn && mNavPop) {
      mNavBtn.onclick = (e) => {
        e.stopPropagation();
        setMobileNavOpen(mNavPop.classList.contains("hidden"));
      };
      mNavPop.onclick = (e) => {
        const it = e.target.closest(".mnav-item");
        if (it) switchView(it.dataset.view);
      };
      document.addEventListener("click", (e) => {
        if (!e.target.closest("#mobile-nav-wrap")) setMobileNavOpen(false);
      });
      document.addEventListener("keydown", (e) => {
        if (e.key === "Escape") setMobileNavOpen(false);
      });
    }
    const cmpScroll = $("#cmp-matrix-pane .table-scroll");
    if (cmpScroll) cmpScroll.addEventListener("scroll", syncCompareScrollCue, { passive: true });
    const handleCiteOver = (e) => {
      const chip = e.target.closest(".cite-chip[data-cite]");
      if (chip) showCitePreview(chip);
    };
    const handleCiteOut = (e) => {
      const chip = e.target.closest(".cite-chip[data-cite]");
      if (chip && !chip.contains(e.relatedTarget)) hideCitePreview();
    };
    ["#chat-thread", "#qa-answer"].forEach((sel) => {
      const host = $(sel);
      if (!host) return;
      host.addEventListener("mouseover", handleCiteOver);
      host.addEventListener("mouseout", handleCiteOut);
      host.addEventListener("focusin", handleCiteOver);
      host.addEventListener("focusout", handleCiteOut);
    });
    document.body.addEventListener("click", (e) => { const g = e.target.closest("[data-goto]"); if (g) switchView(g.dataset.goto); });

    // Left / Right Collapsible Rail Toggles (Option A Shell)
    $("#btn-toggle-left").onclick = () => {
      const compact = isCompactViewport();
      const leftEffectivelyOpen = state.leftOpen && !(compact && state.rightOpen);
      state.leftOpen = !leftEffectivelyOpen;
      if (compact && state.leftOpen) state.rightOpen = false;
      updateShellLayout();
    };
    $("#btn-toggle-right").onclick = () => {
      const compact = isCompactViewport();
      state.rightOpen = !state.rightOpen;
      if (!compact) state.rightUserOverride = state.rightOpen;
      if (compact && state.rightOpen) state.leftOpen = false;
      updateShellLayout();
      if (state.rightOpen) $("#chat-input")?.focus();
    };
    $("#btn-close-left").onclick = () => { state.leftOpen = false; updateShellLayout(); };
    $("#btn-close-right").onclick = () => {
      state.rightOpen = false;
      if (window.innerWidth >= 1180) state.rightUserOverride = false;
      updateShellLayout();
    };
    $("#drawer-backdrop").onclick = () => {
      state.leftOpen = false;
      state.rightOpen = false;
      updateShellLayout();
    };
    const handleViewportSync = () => {
      if (document.documentElement.clientWidth > 780) setMobileNavOpen(false);
      hideCitePreview();
      updateShellLayout();
      if (state.activeView === "compare") syncCompareScrollCue();
    };
    window.addEventListener("resize", handleViewportSync);
    if (compactViewportMQ) {
      if (compactViewportMQ.addEventListener) compactViewportMQ.addEventListener("change", handleViewportSync);
      else if (compactViewportMQ.addListener) compactViewportMQ.addListener(handleViewportSync);
    }
    if (typeof ResizeObserver !== "undefined") {
      new ResizeObserver(handleViewportSync).observe(document.documentElement);
    }

    window.addEventListener("blur", hideTooltip);

    // Command Stage Home (Option C Entry -> Drills into Option A Workspace)
    const submitHomePrompt = () => {
      closeHomeMentionPop();
      const ta = $("#home-prompt-input");
      const text = (ta?.value || "").trim();
      const mentioned = state.homeMentionIds.filter((id) => state.papers.some((p) => p.id === id));
      if (!text) {
        state.chatScope = "selected";
        renderAgentScope();
        state.rightUserOverride = true;
        switchView("library");
        state.rightOpen = true;
        updateShellLayout();
        $("#chat-input")?.focus();
        return;
      }
      ta.value = "";
      state.homeMentionIds = [];
      renderHomeMentionBar();
      let scope = "selected";
      if (mentioned.length === 1) {
        state.activePaperId = mentioned[0];
        scope = "current";
        renderLibraryList();
        renderReadingCard();
      }
      state.chatScope = scope;
      renderAgentScope();
      state.rightUserOverride = true;
      switchView("library");
      state.rightOpen = true;
      updateShellLayout();
      sendAgentChat(text, scope, mentioned.length ? mentioned : null);
    };
    $("#home-btn-send").onclick = submitHomePrompt;
    const homeTa = $("#home-prompt-input");
    const mentionPop = $("#home-mention-pop");
    if (homeTa) {
      homeTa.addEventListener("input", updateHomeMentionPop);
      homeTa.addEventListener("click", updateHomeMentionPop);
      homeTa.onkeydown = (e) => {
        const popOpen = mentionPop && !mentionPop.classList.contains("hidden");
        if (popOpen && state.homeMentionItems.length) {
          if (e.key === "ArrowDown") {
            e.preventDefault();
            state.homeMentionActiveIdx = (state.homeMentionActiveIdx + 1) % state.homeMentionItems.length;
            renderHomeMentionPopList();
            return;
          }
          if (e.key === "ArrowUp") {
            e.preventDefault();
            state.homeMentionActiveIdx = (state.homeMentionActiveIdx - 1 + state.homeMentionItems.length) % state.homeMentionItems.length;
            renderHomeMentionPopList();
            return;
          }
          if ((e.key === "Enter" || e.key === "Tab") && !e.isComposing) {
            e.preventDefault();
            insertHomeMention(state.homeMentionItems[state.homeMentionActiveIdx]);
            return;
          }
          if (e.key === "Escape") {
            e.preventDefault();
            closeHomeMentionPop();
            return;
          }
        }
        if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
          e.preventDefault();
          submitHomePrompt();
        }
      };
    }
    if (mentionPop) {
      mentionPop.onmousedown = (e) => e.preventDefault();
      mentionPop.onclick = (e) => {
        const btn = e.target.closest("[data-mli]");
        if (!btn) return;
        insertHomeMention(state.homeMentionItems[Number(btn.dataset.mli)]);
      };
      document.addEventListener("click", (e) => {
        if (!e.target.closest("#home-composer-wrap")) closeHomeMentionPop();
      });
    }
    $("#home-btn-upload").onclick = () => openImportModal("upload");
    $("#home-btn-arxiv").onclick = () => openImportModal("arxiv");
    const homeHeadAdd = $("#home-head-add");
    if (homeHeadAdd) homeHeadAdd.onclick = () => openImportModal("upload");
    const packMenuBtn = $("#pack-menu-btn");
    const packMenuPop = $("#pack-menu-pop");
    if (packMenuBtn && packMenuPop) {
      packMenuBtn.onclick = (e) => {
        e.stopPropagation();
        const willOpen = packMenuPop.classList.contains("hidden");
        packMenuPop.classList.toggle("hidden", !willOpen);
        packMenuBtn.setAttribute("aria-expanded", String(willOpen));
      };
      document.addEventListener("click", (e) => {
        if (!e.target.closest("#pack-menu-wrap")) closePackMenu();
      });
    }

    // Library
    const openImpBtn = $("#btn-open-import");
    if (openImpBtn) openImpBtn.onclick = () => openImportModal("upload");
    const openPasteBtn = $("#btn-open-paste");
    if (openPasteBtn) openPasteBtn.onclick = () => openImportModal("paste");
    $("#lib-filter-input").oninput = renderLibraryList;
    $("#btn-sel-all").onclick = async () => { state.papers.forEach((p) => (p.selected = true)); await fetch("/api/papers/select", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ all: true, selected: true }) }); state.ideasKey = ""; state.reviewKey = ""; renderHomePapers(); renderLibraryList(); if (state.activeView === "compare") renderCompareMatrix(); };
    $("#btn-sel-none").onclick = async () => { state.papers.forEach((p) => (p.selected = false)); await fetch("/api/papers/select", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ all: true, selected: false }) }); state.ideasKey = ""; state.reviewKey = ""; renderHomePapers(); renderLibraryList(); if (state.activeView === "compare") renderCompareMatrix(); };

    // Import Modal
    $("#close-import-btn").onclick = () => $("#import-modal").classList.add("hidden");
    $("#import-modal").onclick = (e) => { if (e.target.id === "import-modal") $("#import-modal").classList.add("hidden"); };
    $$("#import-tabs .subtab").forEach((b) => (b.onclick = () => switchImportTab(b.dataset.itab)));
    const dz = $("#pdf-dropzone"), fi = $("#pdf-file-input");
    dz.onclick = () => fi.click();
    fi.onchange = () => setPendingFile(fi.files?.[0]);
    dz.ondragover = (e) => { e.preventDefault(); dz.classList.add("dragover"); };
    dz.ondragleave = () => dz.classList.remove("dragover");
    dz.ondrop = (e) => { e.preventDefault(); dz.classList.remove("dragover"); setPendingFile(e.dataTransfer?.files?.[0]); };
    $("#btn-submit-upload").onclick = submitUpload;
    $("#btn-search-arxiv").onclick = () => runArxivSearch();
    $("#arxiv-query-input").onkeydown = (e) => { if (e.key === "Enter") runArxivSearch(); };
    $$(".arxiv-quick").forEach((b) => (b.onclick = () => runArxivSearch(b.dataset.aq)));
    $("#btn-submit-paste").onclick = submitPaste;

    // Compare & QA + Multi-Turn Agent
    const cmpExpBtn = $("#cmp-export-btn");
    const cmpExpPop = $("#cmp-export-pop");
    const closeCmpExportMenu = () => {
      cmpExpPop?.classList.add("hidden");
      cmpExpBtn?.setAttribute("aria-expanded", "false");
    };
    if (cmpExpBtn && cmpExpPop) {
      cmpExpBtn.onclick = (e) => {
        e.stopPropagation();
        const willOpen = cmpExpPop.classList.contains("hidden");
        cmpExpPop.classList.toggle("hidden", !willOpen);
        cmpExpBtn.setAttribute("aria-expanded", String(willOpen));
      };
      document.addEventListener("click", (e) => {
        if (!e.target.closest("#cmp-export-wrap")) closeCmpExportMenu();
      });
    }
    $("#btn-export-cmp-md").onclick = () => { closeCmpExportMenu(); exportCompareMarkdown(); };
    $("#btn-export-cmp-csv").onclick = () => { closeCmpExportMenu(); exportCompareCsv(); };
    $$("#qa-mode-switcher .seg-btn").forEach((b) => (b.onclick = () => switchQaMode(b.dataset.qamode)));
    $("#btn-toggle-toolbox").onclick = () => $("#agent-toolbox").classList.toggle("hidden");
    $("#btn-reset-chat").onclick = resetAgentChat;
    $("#btn-send-chat").onclick = () => {
      if (state.chatAbort) {
        stopAgentChat();
      } else {
        sendAgentChat();
      }
    };
    $("#chat-input").onkeydown = (e) => {
      if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
        e.preventDefault();
        if (!state.chatAbort) sendAgentChat();
      }
    };
    const chatPromptsEl = $("#chat-prompts");
    if (chatPromptsEl) {
      chatPromptsEl.onclick = (e) => {
        const b = e.target.closest(".chip");
        if (b) sendAgentChat(b.dataset.cq, b.dataset.scope || null);
      };
    }
    const scopeRow = $("#dock-scope-row");
    if (scopeRow) {
      scopeRow.onclick = (e) => {
        const b = e.target.closest("[data-scope]");
        if (!b) return;
        const next = b.dataset.scope;
        if (next === "current" || next === "selected") {
          state.chatScope = next;
          renderAgentScope();
          $("#chat-input")?.focus();
        }
      };
    }
    $("#btn-run-qa").onclick = () => runQA();
    $("#qa-input").onkeydown = (e) => { if (e.key === "Enter") runQA(); };
    $("#qa-prompts").onclick = (e) => { const b = e.target.closest(".chip"); if (b) runQA(b.dataset.q); };

    // Studio
    $$("#studio-switcher .seg-btn").forEach((b) => (b.onclick = () => switchStudioMode(b.dataset.studio)));
    $("#btn-mine-ideas").onclick = runIdeaMining;
    $("#idea-focus-input").onkeydown = (e) => { if (e.key === "Enter") runIdeaMining(); };
    const studioExpBtn = $("#studio-export-btn");
    const studioExpPop = $("#studio-export-pop");
    if (studioExpBtn && studioExpPop) {
      studioExpBtn.onclick = (e) => {
        e.stopPropagation();
        const willOpen = studioExpPop.classList.contains("hidden");
        studioExpPop.classList.toggle("hidden", !willOpen);
        studioExpBtn.setAttribute("aria-expanded", String(willOpen));
      };
      document.addEventListener("click", (e) => {
        if (!e.target.closest("#studio-export-wrap")) closeStudioExportMenu();
      });
      document.addEventListener("keydown", (e) => {
        if (e.key === "Escape") closeStudioExportMenu();
      });
    }
    $("#btn-open-proposal").onclick = () => { closeStudioExportMenu(); openExportGenerator("proposal"); };
    $("#btn-open-slides").onclick = () => { closeStudioExportMenu(); openExportGenerator("slides", "group_meeting"); };

    // Export Preview Modal
    $("#close-export-btn").onclick = () => $("#export-modal").classList.add("hidden");
    $("#export-modal").onclick = (e) => { if (e.target.id === "export-modal") $("#export-modal").classList.add("hidden"); };
    $$("#exp-slides-seg .mini-seg-btn").forEach((b) => (b.onclick = () => openExportGenerator("slides", b.dataset.dtype)));
    $$("#exp-view-seg .mini-seg-btn").forEach((b) => (b.onclick = () => {
      state.exportViewMode = b.dataset.emode;
      renderExportModalBody();
    }));
    $("#btn-exp-copy").onclick = () => state.exportDoc && copyText(state.exportDoc.markdown, "已复制 Markdown 全文");
    $("#btn-exp-download").onclick = () => state.exportDoc && downloadBlob(state.exportDoc.markdown, state.exportDoc.filename, "text/markdown;charset=utf-8");
    $("#btn-gen-review").onclick = runRelatedWork;
    $("#btn-copy-review").onclick = () => state.reviewData && copyText(state.reviewData.draft_md, "已复制综述正文");
    $("#btn-export-review").onclick = () => state.reviewData && downloadBlob(state.reviewData.draft_md, "related-work.md", "text/markdown;charset=utf-8");
    $("#btn-copy-bib").onclick = () => state.reviewData && copyText(state.reviewData.bibtex, "已复制全部 BibTeX");
    $("#btn-export-bib").onclick = () => state.reviewData && downloadBlob(state.reviewData.bibtex, "references.bib", "text/plain;charset=utf-8");

    // Graph & Expert Tool
    $$("#graph-mode-switcher .seg-btn").forEach((b) => (b.onclick = () => switchGraphMode(b.dataset.gmode)));
    $$("#kg-workspace-pane .subtab").forEach((b) => (b.onclick = () => switchKgSubtab(b.dataset.subtab)));
    $("#btn-run-agent").onclick = runSciErcAgent;
    $("#query-input").onkeydown = (e) => { if (e.key === "Enter") runSciErcAgent(); };
    $("#sim-retry-toggle").onchange = runSciErcAgent;
    $("#topk-select").onchange = runSciErcAgent;
    $("#corpus-select").onchange = runSciErcAgent;
    const kgScopeSeg = $("#kg-scope-seg");
    if (kgScopeSeg) {
      kgScopeSeg.onclick = (e) => {
        const b = e.target.closest("[data-kgscope]");
        if (!b) return;
        const next = b.dataset.kgscope === "focus" ? "focus" : "all";
        if (next === state.graphScope) return;
        state.graphScope = next;
        state.activeRelFilter = "ALL";
        state.selectedTripleId = null;
        state.selectedNode = null;
        state.selectedPathEdgeIds = null;
        $$("#kg-scope-seg .mini-seg-btn").forEach((x) => x.classList.toggle("active", x.dataset.kgscope === next));
        if (state.kgPayload) {
          renderRelFilterBar(getScopedGraphContext().triples);
          renderMultiHopMenu();
          renderTripleCards();
          renderFocusCard();
          buildAndRenderGraph();
        }
      };
    }
    const kgLangSeg = $("#kg-lang-seg");
    if (kgLangSeg) {
      kgLangSeg.onclick = (e) => {
        const b = e.target.closest("[data-kglang]");
        if (!b) return;
        const next = ["zh", "bi", "en"].includes(b.dataset.kglang) ? b.dataset.kglang : "bi";
        if (next === state.graphLang) return;
        state.graphLang = next;
        $$("#kg-lang-seg .mini-seg-btn").forEach((x) => x.classList.toggle("active", x.dataset.kglang === next));
        if (state.kgPayload) {
          renderRelFilterBar(getScopedGraphContext().triples);
          renderMultiHopMenu();
          renderTripleCards();
          renderFocusCard();
          buildAndRenderGraph();
        }
      };
    }
    $("#kg-drawer-toggle").onclick = () => setKgDrawerOpen(!state.kgDrawerOpen);
    $("#kg-drawer-close").onclick = () => setKgDrawerOpen(false);
    $("#kg-chain-btn").onclick = (e) => {
      e.stopPropagation();
      const pop = $("#multihop-box");
      setKgChainMenuOpen(pop.classList.contains("hidden"));
    };
    $("#kg-chain-clear").onclick = (e) => {
      e.stopPropagation();
      clearKgSelection();
    };
    document.addEventListener("click", (e) => {
      if (!e.target.closest("#kg-chain-wrap")) setKgChainMenuOpen(false);
    });
    document.addEventListener("keydown", (e) => {
      if (e.key !== "Escape" || state.activeView !== "graph") return;
      const pop = $("#multihop-box");
      if (pop && !pop.classList.contains("hidden")) {
        setKgChainMenuOpen(false);
      } else if (state.kgDrawerOpen) {
        setKgDrawerOpen(false);
      } else if (state.selectedNode || state.selectedTripleId || state.selectedPathEdgeIds) {
        clearKgSelection();
      }
    });
    $("#kg-zoom-in").onclick = () => zoomKg(1.18);
    $("#kg-zoom-out").onclick = () => zoomKg(0.84);
    $("#kg-reset").onclick = fitKgToView;
    initKgPanZoom();

    // Single extractor
    $("#mode-visual-btn").onclick = () => { state.extractMode = "visual"; $("#mode-visual-btn").classList.add("active"); $("#mode-raw-btn").classList.remove("active"); $("#extract-visual-pane").classList.remove("hidden"); $("#extract-raw-pane").classList.add("hidden"); };
    $("#mode-raw-btn").onclick = () => { state.extractMode = "raw"; $("#mode-raw-btn").classList.add("active"); $("#mode-visual-btn").classList.remove("active"); $("#extract-visual-pane").classList.add("hidden"); $("#extract-raw-pane").classList.remove("hidden"); };
    const grabSel = (target) => { const ta = $("#plain-sent-input"), s = ta.value.slice(ta.selectionStart, ta.selectionEnd).trim(); if (!s) return showToast("请先用鼠标选中一个词，或点下方快捷推荐词"); $(target === "head" ? "#head-ent-input" : "#tail-ent-input").value = s; updateLivePreview(); };
    $("#btn-set-head").onclick = () => grabSel("head");
    $("#btn-set-tail").onclick = () => grabSel("tail");
    $("#btn-swap-ent").onclick = () => { const h = $("#head-ent-input").value; $("#head-ent-input").value = $("#tail-ent-input").value; $("#tail-ent-input").value = h; updateLivePreview(); };
    $("#plain-sent-input").oninput = () => { renderSuggestChips(); updateLivePreview(); };
    ["head-ent-input", "tail-ent-input"].forEach((id) => ($(`#${id}`).oninput = updateLivePreview));
    $("#btn-run-extract").onclick = () => runExtract(false);
    $("#btn-sim-halluc").onclick = () => runExtract(true);
    $("#btn-copy-json").onclick = (e) => { e.preventDefault(); e.stopPropagation(); copyText(state.lastExtractJson, "已复制 JSON"); };

    // Tech perspective & interactive SVG architecture nodes
    $("#perspective-switcher").onclick = (e) => { const b = e.target.closest(".seg-btn"); if (b) renderPerspective(b.dataset.role); };
    const archFlowEl = $("#arch-flow");
    if (archFlowEl) {
      archFlowEl.onclick = (e) => { const g = e.target.closest("[data-role-jump]"); if (g) renderPerspective(g.dataset.roleJump); };
      archFlowEl.onkeydown = (e) => {
        if (e.key === "Enter" || e.key === " ") {
          const g = e.target.closest("[data-role-jump]");
          if (g) { e.preventDefault(); renderPerspective(g.dataset.roleJump); }
        }
      };
    }

    // Guide quick actions
    const guideCfgBtn = $("#guide-open-config");
    if (guideCfgBtn) guideCfgBtn.onclick = openConfigModal;
    const guideUpBtn = $("#guide-open-upload");
    if (guideUpBtn) guideUpBtn.onclick = () => openImportModal("upload");

    // Standalone Tech Benchmarks button & back control
    const openTechBtn = $("#open-tech-btn");
    if (openTechBtn) openTechBtn.onclick = () => switchView("tech", true);
    const techBackBtn = $("#btn-tech-back");
    if (techBackBtn) techBackBtn.onclick = () => switchView(lastNonTechView || "home", true);

    // Engine Config modal
    $("#open-config-btn").onclick = openConfigModal;
    $("#close-config-btn").onclick = () => $("#config-modal").classList.add("hidden");
    $("#btn-cancel-cfg").onclick = () => $("#config-modal").classList.add("hidden");
    $("#config-modal").onclick = (e) => { if (e.target.id === "config-modal") $("#config-modal").classList.add("hidden"); };
    const cfgModeSeg = $("#cfg-mode-seg");
    if (cfgModeSeg) {
      cfgModeSeg.addEventListener("click", (e) => {
        const btn = e.target.closest(".seg-btn[data-mode]");
        if (btn) applyConfigModalMode(btn.dataset.mode, true);
      });
    }
    $$("#cfg-online-presets .preset-opt").forEach((b) => {
      b.onclick = () => {
        const p = ENGINE_PRESETS[b.dataset.preset];
        if (!p) return;
        modeDrafts.api = { url: p.url, model: p.model, key: modeDrafts.api.key || "" };
        applyConfigModalMode("api", false);
      };
    });
    $$("#cfg-local-presets .preset-opt").forEach((b) => {
      b.onclick = () => {
        const p = ENGINE_PRESETS[b.dataset.localPreset];
        if (!p) return;
        modeDrafts.vllm = { url: p.url, model: p.model, key: modeDrafts.vllm.key || "" };
        applyConfigModalMode("vllm", false);
      };
    });
    $("#cfg-url")?.addEventListener("input", syncOnlinePresetHighlight);
    $("#cfg-model")?.addEventListener("input", syncOnlinePresetHighlight);
    $("#btn-test-conn").onclick = testConnection;
    $("#btn-save-cfg").onclick = saveConfig;

    document.addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        if (state.activeView === "home") {
          $("#home-prompt-input")?.focus();
        } else {
          if (state.activeView === "guide" || state.activeView === "tech") switchView("library");
          state.rightOpen = true;
          if (window.innerWidth >= 1180) state.rightUserOverride = true;
          updateShellLayout();
          $("#chat-input")?.focus();
        }
        return;
      }
      if (e.key === "Escape") {
        $("#config-modal").classList.add("hidden");
        $("#import-modal").classList.add("hidden");
        $("#export-modal").classList.add("hidden");
        closePackMenu();
        $("#cmp-export-pop")?.classList.add("hidden");
        $("#cmp-export-btn")?.setAttribute("aria-expanded", "false");
      }
    });
  }

  // ==================== v3.5 MULTI-TURN TOOL-CALLING AGENT & EXPORT MODAL ====================
  async function loadAgentTools() {
    try {
      const resp = await fetch("/api/agent/tools");
      const data = await resp.json();
      state.agentTools = data.tools || [];
      state.enabledTools = new Set(state.agentTools.filter((t) => t.default_enabled !== false).map((t) => t.name));
      renderToolbox();
      renderChatThread();
    } catch (_) {
      renderChatThread();
    }
  }

  function renderToolbox() {
    const grid = $("#agent-toolbox-grid");
    const cnt = $("#toolbox-count");
    if (!grid) return;
    if (cnt) cnt.textContent = `${state.enabledTools.size}/${state.agentTools.length}`;
    grid.innerHTML = state.agentTools
      .map((t) => {
        const checked = state.enabledTools.has(t.name) ? "checked" : "";
        const tag = t.requires_network ? `<span class="tool-tag">联网</span>` : t.category === "expert_model" ? `<span class="tool-tag">专家模型</span>` : "";
        return `
        <label class="tool-toggle-card">
          <input type="checkbox" data-tool="${esc(t.name)}" ${checked} />
          <div>
            <div class="tool-toggle-name"><span>${esc(t.name_zh)}</span>${tag}</div>
            <div class="tool-toggle-code">${esc(t.name)}</div>
            <div class="tool-toggle-desc">${esc(t.plain_desc)}</div>
          </div>
        </label>`;
      })
      .join("");
    grid.onchange = (e) => {
      const cb = e.target.closest("input[data-tool]");
      if (!cb) return;
      if (cb.checked) state.enabledTools.add(cb.dataset.tool);
      else state.enabledTools.delete(cb.dataset.tool);
      if (cnt) cnt.textContent = `${state.enabledTools.size}/${state.agentTools.length}`;
    };
  }

  function switchQaMode(mode) {
    state.qaMode = mode === "rag" ? "rag" : "matrix";
    $$("#qa-mode-switcher .seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.qamode === state.qaMode));
    $("#cmp-matrix-pane")?.classList.toggle("hidden", state.qaMode !== "matrix");
    $("#qa-rag-pane")?.classList.toggle("hidden", state.qaMode !== "rag");
  }

  function renderChatEvidences(evidences) {
    state.chatActiveEvidences = evidences || [];
    const drawer = $("#chat-ev-drawer");
    const cntEl = $("#chat-ev-count");
    if (cntEl) cntEl.textContent = `${state.chatActiveEvidences.length} 条`;
    const box = $("#chat-ev-list");
    if (!box) return;
    if (!state.chatActiveEvidences.length) {
      if (drawer) {
        drawer.open = false;
        drawer.classList.add("hidden");
      }
      box.innerHTML = "";
      return;
    }
    drawer?.classList.remove("hidden");
    box.innerHTML = state.chatActiveEvidences
      .map(
        (ev, idx) => `
      <div class="ev-card" id="chat-ev-${idx}" data-cite="${ev.cite}" style="cursor:pointer;" title="点击在中栏打开该论文">
        <div class="ev-head">
          <span class="mono" style="color:var(--primary);font-weight:700;">[${ev.cite}]</span>
          <span class="ev-sec">${esc(ev.section || "正文")}</span>
        </div>
        <div class="ev-title">${esc(ev.title || "")}</div>
        <div class="ev-text">${esc(ev.text || "")}</div>
      </div>`
      )
      .join("");
    box.onclick = (e) => {
      const card = e.target.closest(".ev-card[data-cite]");
      if (card) focusCitedPaperInCenter(Number(card.dataset.cite));
    };
  }

  function focusCitedPaperInCenter(citeNum) {
    const sel = getSelectedPapers();
    const target = sel[Number(citeNum) - 1];
    if (!target) return false;
    state.activePaperId = target.id;
    renderLibraryList();
    renderReadingCard();
    if (state.activeView !== "library") {
      state.rightUserOverride = true;
      switchView("library");
      state.rightOpen = true;
      updateShellLayout();
    }
    showToast(`已在中栏定位至 [${citeNum}] ${target.title_zh || target.title}`);
    return true;
  }

  function highlightChatCite(citeNum) {
    const drawer = $("#chat-ev-drawer");
    if (drawer && state.chatActiveEvidences.length) {
      drawer.open = true;
      $$("#chat-thread .trace-box[open]").forEach((d) => { d.open = false; });
    }
    const cards = $$("#chat-ev-list .ev-card");
    let firstMatch = null;
    cards.forEach((c) => {
      const hit = Number(c.dataset.cite) === Number(citeNum);
      c.classList.toggle("active", hit);
      c.classList.remove("flash");
      if (hit) {
        void c.offsetWidth;
        c.classList.add("flash");
        if (!firstMatch) firstMatch = c;
      }
    });
    if (firstMatch) {
      firstMatch.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
    focusCitedPaperInCenter(citeNum);
  }

  function setChatStreamingUi(streaming) {
    const btn = $("#btn-send-chat");
    const memPill = $("#chat-mem-pill");
    if (btn) {
      btn.disabled = false;
      btn.classList.toggle("btn-stop", streaming);
      btn.classList.toggle("btn-primary", !streaming);
      btn.innerHTML = streaming ? `<span class="stop-sq" aria-hidden="true"></span><span>停止</span>` : "发送";
      btn.title = streaming ? "中止当前回答生成" : "发送消息 (Enter)";
      btn.setAttribute("aria-label", streaming ? "停止生成" : "发送消息");
    }
    if (memPill) {
      memPill.textContent = streaming
        ? "正在实时生成回答…"
        : state.chatTurnCount > 0
        ? `会话记忆 ${state.chatTurnCount} 轮`
        : "Ctrl+K 随时呼出";
    }
  }

  function stopAgentChat() {
    if (state.chatAbort) {
      try { state.chatAbort.abort(); } catch (_) {}
      state.chatAbort = null;
    }
  }

  function renderLiveTraceHtml(m) {
    const steps = m.steps || [];
    const elapsedSec = ((Date.now() - (m.startedAt || Date.now())) / 1000).toFixed(1);
    const stepRows = steps
      .map(
        (s) => `
      <div class="lt-step">
        <span class="lt-step-l">
          <span class="${s.ok !== false ? "lt-ic-ok" : "lt-ic-bad"}">${s.ok !== false ? "✓" : "✕"}</span>
          <span>${esc(s.thought || s.tool_zh || s.tool)}</span>
        </span>
        <span class="lt-ms mono">${s.ms >= 1000 ? `${(s.ms / 1000).toFixed(1)}s` : `${s.ms} ms`}</span>
      </div>`
      )
      .join("");
    const activeLabel = m.activeStep || m.statusLabel || "正在准备检索与分析…";
    const activeRow = `
      <div class="lt-step active">
        <span class="lt-step-l">
          <span class="lt-ic-run" aria-hidden="true">●</span>
          <span>${esc(activeLabel)}</span>
        </span>
        <span class="lt-ms mono">进行中</span>
      </div>`;
    const thoughtHtml = m.reasoning
      ? `<div class="lt-thought">${esc(m.reasoning)}</div>`
      : "";
    return `
      <div class="live-trace" aria-live="polite">
        <div class="lt-head">
          <span class="lt-head-l"><span class="lt-pulse" aria-hidden="true"></span><span>执行与思考过程（完成后自动折叠）</span></span>
          <span class="lt-elapsed mono" data-lt-timer>${elapsedSec}s</span>
        </div>
        ${stepRows}
        ${activeRow}
        ${thoughtHtml}
      </div>`;
  }

  function renderAssistantBodyHtml(m) {
    const genericSecs = new Set(["中文速读摘要 (TL;DR)", "原始摘要 (Abstract)", "摘要"]);
    const isOfflineLookup =
      !m.streaming &&
      String(m.engine_used || "").includes("离线") &&
      (m.steps || []).length === 1 &&
      m.steps[0]?.tool === "search_paper_sections" &&
      (m.evidences || []).length >= 2 &&
      !m.artifacts?.length &&
      !m.arxiv_candidates?.length &&
      !m.extracted_triple;

    if (isOfflineLookup) {
      const leadMatch = String(m.content || "").match(/^([^\n]+)/);
      const leadHtml = leadMatch ? `<p style="margin:0 0 6px;">${renderSimpleMarkdown(leadMatch[1], true).replace(/^<p>|<\/p>$/g, "")}</p>` : "";
      const cards = m.evidences
        .map((ev, ei) => {
          const cleanTxt = String(ev.text || "").replace(/\s*\n+\s*/g, "；").trim();
          const sec = String(ev.section || "").trim();
          const secTag = sec && !genericSecs.has(sec) ? `<span class="ag-ev-sec">· ${esc(sec)}</span>` : "";
          const title = ev.title || `文献 [${ev.cite}]`;
          return `
          <details class="ag-ev-card" ${ei === 0 ? "open" : ""}>
            <summary>
              <span class="ag-ev-head">
                <span class="ag-ev-title">
                  <button class="cite-chip" data-cite="${esc(ev.cite)}" type="button">[${esc(ev.cite)}]</button>
                  <span>${esc(title)}</span>
                  ${secTag}
                </span>
                <span class="ag-ev-preview">${esc(cleanTxt.slice(0, 62))}${cleanTxt.length > 62 ? "…" : ""}</span>
              </span>
              <svg class="ag-ev-chev" viewBox="0 0 16 16" width="12" height="12" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M6 4l4 4-4 4"/></svg>
            </summary>
            <div class="ag-ev-body">${esc(cleanTxt)}</div>
          </details>`;
        })
        .join("");
      return `${leadHtml}<div class="ag-ev-stack">${cards}</div><div class="ag-ev-tip">在右上角点击「模型 API」接入在线大模型后，可进行更深入的语义综合与对比改写。</div>`;
    }

    const baseHtml = m.content ? renderSimpleMarkdown(m.content, true) : "";
    if (m.streaming) {
      if (!baseHtml) return "";
      const withCursor = baseHtml.replace(/(<\/(?:p|li|h[1-6]|blockquote)>)\s*$/i, `<span class="stream-cursor" aria-hidden="true"></span>$1`);
      return withCursor === baseHtml ? `${baseHtml}<span class="stream-cursor" aria-hidden="true"></span>` : withCursor;
    }
    const stoppedNote = m.stopped ? `<div class="stream-stopped-note">已停止生成（已保留当前输出内容）。</div>` : "";
    return `${baseHtml}${stoppedNote}`;
  }

  function renderChatThread() {
    const box = $("#chat-thread");
    if (!box) return;
    const memPill = $("#chat-mem-pill");
    if (memPill) {
      memPill.textContent = state.chatAbort
        ? "正在实时生成回答…"
        : state.chatTurnCount > 0
        ? `会话记忆 ${state.chatTurnCount} 轮`
        : "Ctrl+K 随时呼出";
    }
    if (!state.chatMessages.length) {
      const p0 = getPaperDisplayLabel(state.papers[0], 14);
      const p1 = getPaperDisplayLabel(state.papers[1], 14);
      const compareLabel = state.papers.length >= 2 ? `对比 ${p0} 和 ${p1} 的方法与局限` : "总结当前论文的核心方法与局限";
      const comparePrompt = state.papers.length >= 2 ? "对比一下第 1 篇和第 2 篇的方法与局限" : "请帮我总结这篇论文的核心方法、实验结果与主要局限";
      const prompts = [
        { label: compareLabel, q: comparePrompt, scope: state.papers.length >= 2 ? "selected" : "current" },
        { label: "梳理已选论文的共性不足与创新点", q: "先查这些论文的局限性，再帮我挖开题创新点", scope: "selected" },
        { label: "去 arXiv 补搜 3 篇最新相关论文", q: "帮我联网去 arXiv 补搜 3 篇最新相关论文", scope: "selected" },
        { label: "生成一份组会精读 PPT 大纲", q: "帮我生成一份组会论文精读 PPT 大纲", scope: "selected" },
      ];
      box.innerHTML = `
        <div class="a1-empty">
          <div class="a1-empty-intro">
            <span class="a1-empty-mark" aria-hidden="true">
              <svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round"><circle cx="6" cy="7" r="2.2"/><circle cx="18" cy="7" r="2.2"/><circle cx="12" cy="18" r="2.2"/><line x1="8.1" y1="7" x2="15.9" y2="7"/><line x1="7.2" y1="8.9" x2="10.9" y2="16.1"/><line x1="16.8" y1="8.9" x2="13.1" y2="16.1"/></svg>
            </span>
            <div class="a1-empty-title">基于你的文献提问</div>
            <p class="a1-empty-desc">回答自动附带编号引用，点击 [1] 可同步跳到对应论文并展开原文依据。</p>
          </div>
          <div class="a1-empty-list">
            ${prompts
              .map(
                (item) => `<button class="a1-empty-item" data-empty-q="${esc(item.q)}" data-scope="${esc(item.scope)}" type="button">
                  <span>${esc(item.label)}</span>
                  <svg class="a1-empty-arrow" viewBox="0 0 24 24" width="13.5" height="13.5" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><line x1="5" y1="12" x2="19" y2="12"/><polyline points="12 5 19 12 12 19"/></svg>
                </button>`
              )
              .join("")}
          </div>
        </div>`;
      box.onclick = (e) => {
        const b = e.target.closest("[data-empty-q]");
        if (b) sendAgentChat(b.dataset.emptyQ, b.dataset.scope || null);
      };
      return;
    }

    state.chatArxivMap = {};
    state.chatArtifactMap = {};
    box.innerHTML = state.chatMessages
      .map((m, mi) => {
        if (m.role === "user") {
          return `
          <div class="chat-msg user">
            <div class="chat-bubble">${esc(m.content)}</div>
          </div>`;
        }
        const steps = m.steps || [];
        const allOk = steps.every((s) => s.ok !== false);
        const stepLabels = steps.map((s) => esc(s.tool_zh)).join(" · ");
        const savedReasoningHtml = m.reasoning ? `<div class="trace-reasoning">${esc(m.reasoning)}</div>` : "";
        const traceSummary = steps.length
          ? `已完成 ${steps.length} 步调用 · ${stepLabels}`
          : m.reasoning
          ? "查看模型思考过程"
          : "";
        const traceHtml = m.streaming
          ? renderLiveTraceHtml(m)
          : steps.length || m.reasoning
          ? `<details class="trace-box">
              <summary title="${stepLabels || "思考过程"}">
                <span class="trace-dot ${allOk ? "" : "warn"}" aria-hidden="true"></span>
                <span class="trace-summary-text">${traceSummary}</span>
                <svg class="trace-chev" viewBox="0 0 24 24" width="12.5" height="12.5" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="9 18 15 12 9 6"/></svg>
              </summary>
              <div class="trace-steps">
                ${savedReasoningHtml}
                ${steps
                  .map((s) => {
                    const argStr = Object.keys(s.params || {}).length ? JSON.stringify(s.params) : "";
                    return `
                  <div class="trace-step ${s.ok ? "" : "fail"}">
                    <div class="trace-step-head">
                      <span>${s.step}. ${esc(s.tool_zh)}</span>
                      <span class="mono ${s.ok ? "gate-ok" : "gate-bad"}">${s.ok ? "✓" : "✕"} ${esc(s.ms)} ms</span>
                    </div>
                    <div class="trace-thought">${esc(s.thought)}</div>
                    ${argStr ? `<div class="trace-args">${esc(argStr.slice(0, 180))}${argStr.length > 180 ? "…" : ""}</div>` : ""}
                    <div class="trace-obs">${esc(s.summary)}</div>
                  </div>`;
                  })
                  .join("")}
              </div>
            </details>`
          : "";

        const tripleHtml = m.extracted_triple
          ? `<div class="chat-triple-pill">
              <strong style="color:#1e4388;">${esc(m.extracted_triple.head)}</strong>
              ${relBadgeHtml(m.extracted_triple.relation, "both")}
              <strong style="color:#047857;">${esc(m.extracted_triple.tail)}</strong>
              <span class="mono" style="margin-left:auto;font-size:11px;color:${m.extracted_triple.verified ? "#047857" : "#b91c1c"};">
                ${m.extracted_triple.verified ? "✓ 三重校验通过" : "✕ 已拦截"}
              </span>
            </div>`
          : "";

        const artHtml = (m.artifacts || [])
          .map((art, ai) => {
            const key = `${mi}-${ai}`;
            state.chatArtifactMap[key] = art;
            return `
            <div class="chat-artifact-bar">
              <span><strong>${esc(art.label)}</strong> <span class="mono muted-text">(${esc(art.filename)})</span></span>
              <div style="display:flex;gap:6px;">
                <button class="icon-btn" data-art-prev="${key}" type="button">全屏预览</button>
                <button class="icon-btn" data-art-copy="${key}" type="button">复制</button>
                <button class="btn btn-sm btn-primary" data-art-dl="${key}" type="button">下载 .md</button>
              </div>
            </div>`;
          })
          .join("");

        const arxivHtml = (m.arxiv_candidates || []).length
          ? `<div class="chat-arxiv-list">
              ${m.arxiv_candidates
                .map((r, ri) => {
                  const key = `${mi}-${ri}`;
                  state.chatArxivMap[key] = r;
                  const imported = state.papers.some((p) => p.arxiv_id && p.arxiv_id === r.arxiv_id);
                  return `
                  <div class="arxiv-card">
                    <div class="arxiv-card-top">
                      <div class="arxiv-title">${esc(r.title)}</div>
                      <button class="btn btn-sm ${imported ? "btn-secondary" : "btn-primary"}" data-chat-imp="${key}" ${imported ? "disabled" : ""} type="button">${imported ? "✓ 已在库中" : "一键入库"}</button>
                    </div>
                    <div class="arxiv-meta mono">${esc(r.published)} · arXiv:${esc(r.arxiv_id)} · ${esc((r.authors || "").slice(0, 75))}</div>
                    <div class="arxiv-abs">${esc(r.abstract)}</div>
                  </div>`;
                })
                .join("")}
            </div>`
          : "";

        const evCount = (m.evidences || []).length;
        const footHtml = evCount
          ? `<div class="a1-turn-foot">
              <button class="a1-ev-trigger" data-show-ev="${mi}" type="button">
                <span>查看 ${evCount} 条原文依据</span>
                <svg viewBox="0 0 24 24" width="12" height="12" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="9 18 15 12 9 6"/></svg>
              </button>
            </div>`
          : "";

        return `
        <div class="chat-msg assistant ${m.streaming ? "is-streaming" : ""}" data-mi="${mi}">
          <div class="chat-bubble">
            ${traceHtml}
            <div class="md-body">${renderAssistantBodyHtml(m)}</div>
            ${tripleHtml}
            ${artHtml}
            ${arxivHtml}
            ${footHtml}
          </div>
        </div>`;
      })
      .join("");

    box.scrollTop = box.scrollHeight;
    box.onclick = async (e) => {
      const citeBtn = e.target.closest(".cite-chip");
      if (citeBtn) {
        e.preventDefault();
        e.stopPropagation();
        const msgEl = citeBtn.closest(".chat-msg[data-mi]");
        if (msgEl) {
          const msgObj = state.chatMessages[Number(msgEl.dataset.mi)];
          if (msgObj?.evidences?.length) renderChatEvidences(msgObj.evidences);
        }
        highlightChatCite(citeBtn.dataset.cite);
        return;
      }
      const showEv = e.target.closest("[data-show-ev]");
      if (showEv) {
        const msgObj = state.chatMessages[Number(showEv.dataset.showEv)];
        if (msgObj) {
          renderChatEvidences(msgObj.evidences || []);
          const drawer = $("#chat-ev-drawer");
          if (drawer) drawer.open = true;
        }
        return;
      }
      const pBtn = e.target.closest("[data-art-prev]");
      if (pBtn) {
        const art = state.chatArtifactMap[pBtn.dataset.artPrev];
        if (art) openExportWithDoc({ kind: "artifact", title: art.label, filename: art.filename, markdown: art.markdown, meta: `共 ${art.markdown.length.toLocaleString()} 字符` });
        return;
      }
      const cBtn = e.target.closest("[data-art-copy]");
      if (cBtn) {
        const art = state.chatArtifactMap[cBtn.dataset.artCopy];
        if (art) copyText(art.markdown, "已复制文稿内容");
        return;
      }
      const dBtn = e.target.closest("[data-art-dl]");
      if (dBtn) {
        const art = state.chatArtifactMap[dBtn.dataset.artDl];
        if (art) downloadBlob(art.markdown, art.filename, "text/markdown;charset=utf-8");
        return;
      }
      const impBtn = e.target.closest("[data-chat-imp]");
      if (impBtn && !impBtn.disabled) {
        const item = state.chatArxivMap[impBtn.dataset.chatImp];
        if (!item) return;
        impBtn.disabled = true;
        impBtn.textContent = "解析入库中...";
        try {
          const resp = await fetch("/api/papers/add", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ ...item, source_type: "arxiv" }),
          });
          const res = await resp.json();
          if (res.ok) {
            impBtn.textContent = "✓ 已入库";
            state.ideasKey = "";
            state.reviewKey = "";
            await loadPapers();
            renderCompareMatrix();
            await fetchStatus(false);
            showToast(`已导入 arXiv:${item.arxiv_id}`);
          } else {
            impBtn.disabled = false;
            impBtn.textContent = "重试";
          }
        } catch (_) {
          impBtn.disabled = false;
          impBtn.textContent = "重试";
        }
      }
    };
  }

  async function sendAgentChat(presetText = null, scopeOverride = null, explicitPaperIds = null) {
    if (state.chatAbort) {
      stopAgentChat();
    }
    if (scopeOverride === "current" || scopeOverride === "selected") {
      state.chatScope = scopeOverride;
      renderAgentScope();
    }
    const inp = $("#chat-input");
    const msg = (presetText !== null ? presetText : inp.value).trim();
    if (!msg) return;
    inp.value = "";

    const targetPaperIds =
      Array.isArray(explicitPaperIds) && explicitPaperIds.length
        ? explicitPaperIds
        : getAgentScopePapers().map((p) => p.id);

    const controller = new AbortController();
    state.chatAbort = controller;
    setChatStreamingUi(true);

    const assistantMsg = {
      role: "assistant",
      content: "",
      reasoning: "",
      steps: [],
      activeStep: "",
      statusLabel: "正在分析问题并准备检索…",
      evidences: [],
      arxiv_candidates: [],
      artifacts: [],
      extracted_triple: null,
      streaming: true,
      stopped: false,
      startedAt: Date.now(),
    };
    state.chatMessages.push({ role: "user", content: msg });
    state.chatMessages.push(assistantMsg);
    renderChatThread();

    if (state.chatStreamTimer) clearInterval(state.chatStreamTimer);
    state.chatStreamTimer = setInterval(() => {
      const el = $("#chat-thread [data-lt-timer]");
      if (el) el.textContent = `${((Date.now() - assistantMsg.startedAt) / 1000).toFixed(1)}s`;
    }, 150);

    let rafId = 0;
    const scheduleRender = () => {
      if (rafId) return;
      rafId = requestAnimationFrame(() => {
        rafId = 0;
        renderChatThread();
      });
    };

    const applyFinalPayload = (res) => {
      state.chatSessionId = res.session_id || state.chatSessionId;
      state.chatTurnCount = res.turn || state.chatTurnCount + 1;
      assistantMsg.streaming = false;
      assistantMsg.activeStep = "";
      assistantMsg.content = res.answer_md ?? assistantMsg.content;
      assistantMsg.reasoning = res.reasoning ?? assistantMsg.reasoning;
      assistantMsg.steps = res.steps || assistantMsg.steps;
      assistantMsg.evidences = res.evidences || [];
      assistantMsg.arxiv_candidates = res.arxiv_candidates || [];
      assistantMsg.artifacts = res.artifacts || [];
      assistantMsg.extracted_triple = res.extracted_triple || null;
      assistantMsg.engine_used = res.engine_used;
      assistantMsg.ms = res.ms;
      renderChatEvidences(assistantMsg.evidences);
      const badge = $("#chat-cite-badge");
      const hint = $("#chat-cite-hint");
      if (res.citation_check?.cited?.length) {
        badge?.classList.remove("hidden", "ok", "bad", "neutral");
        badge?.classList.add(res.citation_check.ok ? "ok" : "bad");
        if (badge) {
          badge.textContent = res.citation_check.ok
            ? `引用核验通过 (${res.citation_check.valid.length} 篇)`
            : `越界引用 [${res.citation_check.invalid.join(",")}]`;
        }
        hint?.classList.add("hidden");
      } else {
        badge?.classList.add("hidden");
        hint?.classList.remove("hidden");
      }
    };

    const reqBody = JSON.stringify({
      message: msg,
      session_id: state.chatSessionId || undefined,
      paper_ids: targetPaperIds,
      enabled_tools: Array.from(state.enabledTools),
    });

    try {
      const resp = await fetch("/api/agent/chat/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
        body: reqBody,
        signal: controller.signal,
      });

      const ctype = (resp.headers.get("Content-Type") || "").toLowerCase();
      if (!resp.ok || !resp.body || !ctype.includes("text/event-stream")) {
        // Fallback smoothly to synchronous endpoint if stream proxy is unavailable
        const fb = await fetch("/api/agent/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: reqBody,
          signal: controller.signal,
        });
        const res = await fb.json();
        if (!res.ok) {
          assistantMsg.streaming = false;
          assistantMsg.content = `执行失败：${res.error || "未知错误"}`;
        } else {
          applyFinalPayload(res);
        }
        return;
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";
      let gotDone = false;

      const handleEvent = (ev) => {
        if (!ev || typeof ev !== "object") return;
        if (ev.type === "status") {
          assistantMsg.statusLabel = ev.label || assistantMsg.statusLabel;
          assistantMsg.activeStep = "";
          scheduleRender();
        } else if (ev.type === "step_start") {
          assistantMsg.activeStep = ev.thought || `正在执行 ${ev.tool_zh || ev.tool}…`;
          scheduleRender();
        } else if (ev.type === "step" && ev.step) {
          assistantMsg.steps.push(ev.step);
          assistantMsg.activeStep = "";
          scheduleRender();
        } else if (ev.type === "thought" && ev.delta) {
          assistantMsg.reasoning += ev.delta;
          scheduleRender();
        } else if (ev.type === "delta" && ev.delta) {
          assistantMsg.content += ev.delta;
          scheduleRender();
        } else if (ev.type === "reset") {
          assistantMsg.steps = [];
          assistantMsg.reasoning = "";
          assistantMsg.content = "";
          assistantMsg.activeStep = "";
          assistantMsg.statusLabel = "正在切换至本地文献工具继续分析…";
          scheduleRender();
        } else if (ev.type === "error") {
          gotDone = true;
          assistantMsg.streaming = false;
          assistantMsg.content = `执行失败：${ev.error || "未知错误"}`;
        } else if (ev.type === "done" && ev.payload) {
          gotDone = true;
          applyFinalPayload(ev.payload);
        }
      };

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        let sepIdx;
        while ((sepIdx = buffer.indexOf("\n\n")) !== -1) {
          const rawBlock = buffer.slice(0, sepIdx);
          buffer = buffer.slice(sepIdx + 2);
          const dataLines = rawBlock
            .split(/\r?\n/)
            .filter((ln) => ln.startsWith("data:"))
            .map((ln) => ln.slice(5).trim());
          if (!dataLines.length) continue;
          const payloadStr = dataLines.join("\n");
          if (payloadStr === "[DONE]") break;
          try {
            handleEvent(JSON.parse(payloadStr));
          } catch (_) {}
        }
      }
      if (!gotDone) {
        assistantMsg.streaming = false;
        assistantMsg.activeStep = "";
        if (!assistantMsg.content) assistantMsg.content = "响应已提前结束，请重试。";
      }
    } catch (err) {
      assistantMsg.streaming = false;
      assistantMsg.activeStep = "";
      if (err && err.name === "AbortError") {
        assistantMsg.stopped = true;
        if (!assistantMsg.content) {
          assistantMsg.content = "已中止本次提问。";
          assistantMsg.stopped = false;
        }
      } else {
        assistantMsg.content = `请求异常：${err.message}`;
      }
    } finally {
      if (rafId) cancelAnimationFrame(rafId);
      if (state.chatStreamTimer) {
        clearInterval(state.chatStreamTimer);
        state.chatStreamTimer = null;
      }
      if (state.chatAbort === controller) {
        state.chatAbort = null;
      }
      assistantMsg.streaming = false;
      setChatStreamingUi(false);
      renderChatThread();
    }
  }

  async function resetAgentChat() {
    stopAgentChat();
    if (state.chatSessionId) {
      await fetch("/api/agent/sessions/reset", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: state.chatSessionId }),
      }).catch(() => {});
    }
    state.chatSessionId = "";
    state.chatMessages = [];
    state.chatTurnCount = 0;
    $("#chat-cite-badge").classList.add("hidden");
    $("#chat-cite-hint")?.classList.remove("hidden");
    renderChatThread();
    renderChatEvidences([]);
    showToast("已清空对话与会话记忆");
  }

  function openExportWithDoc(doc) {
    state.exportDoc = doc;
    state.exportViewMode = "preview";
    $("#exp-modal-title").textContent = doc.title || "导出文稿预览";
    $("#exp-slides-seg").classList.toggle("hidden", doc.kind !== "slides");
    if (doc.kind === "slides") {
      $$("#exp-slides-seg .mini-seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.dtype === doc.deckType));
    }
    $("#exp-meta-info").textContent = doc.meta || "";
    renderExportModalBody();
    $("#export-modal").classList.remove("hidden");
  }

  function renderExportModalBody() {
    $$("#exp-view-seg .mini-seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.emode === state.exportViewMode));
    const prev = $("#exp-preview-body");
    const raw = $("#exp-raw-code");
    const md = state.exportDoc?.markdown || "";
    if (state.exportViewMode === "raw") {
      prev.classList.add("hidden");
      raw.classList.remove("hidden");
      raw.textContent = md;
    } else {
      raw.classList.add("hidden");
      prev.classList.remove("hidden");
      prev.innerHTML = renderSimpleMarkdown(md, false);
    }
  }

  async function openExportGenerator(kind, deckType = "group_meeting") {
    const isSlides = kind === "slides";
    openExportWithDoc({
      kind,
      deckType,
      title: isSlides ? "正在生成汇报 PPT 大纲..." : "正在生成完整开题报告初稿...",
      filename: isSlides ? "scigraph-slides.md" : "scigraph-research-proposal.md",
      markdown: "正在整合当前勾选论文的演进脉络、横向对比表、研究空白与消融方案，请稍候...",
      meta: "生成中...",
    });
    try {
      const endpoint = isSlides ? "/api/export/slides" : "/api/export/proposal";
      const resp = await fetch(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          paper_ids: getSelectedPapers().map((p) => p.id),
          deck_type: deckType,
          user_focus: ($("#idea-focus-input")?.value || "").trim(),
        }),
      });
      const res = await resp.json();
      if (!res.ok) {
        openExportWithDoc({ kind, deckType, title: "生成失败", filename: "error.md", markdown: res.error || "未知错误", meta: "" });
        return;
      }
      const meta = isSlides
        ? `共 ${res.slide_count} 页 · ${res.paper_count} 篇文献`
        : `${res.char_count.toLocaleString()} 字 · ${res.paper_count} 篇文献`;
      openExportWithDoc({
        kind,
        deckType: res.deck_type || deckType,
        title: res.title,
        filename: res.filename,
        markdown: res.markdown,
        meta,
      });
    } catch (err) {
      openExportWithDoc({ kind, deckType, title: "请求异常", filename: "error.md", markdown: String(err.message), meta: "" });
    }
  }

  async function init() {
    bindEvents();
    homeMotionController = initHomeMotion();
    const [benchResp] = await Promise.all([fetch("/api/benchmarks"), fetchStatus(false), loadPapers(), loadAgentTools()]);
    state.bench = await benchResp.json();
    state.relMap = Object.fromEntries(state.bench.relations.map((r) => [r.code, r]));
    renderTechStatic();
    renderReadingCard(); // re-render badges now that relMap is ready

    if (!userNavigated) {
      switchView(parseHashView(), "replace");
    } else {
      switchView(state.activeView, false);
    }
  }

  init().catch((err) => console.error("SciGraph v3.0 init failed:", err));
})();
