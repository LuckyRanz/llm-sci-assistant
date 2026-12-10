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
    selectedPathEdgeIds: null,
    graphLayout: "force",
    graphLang: "zh",
    graphScope: "all", // "all" | "focus"
    kgNodes: [],
    kgEdges: [],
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
    return viewName === "home" || viewName === "guide";
  }

  function updateShellLayout() {
    const shell = $("#app-shell");
    if (!shell) return;
    const isFull = isFullCanvasView(state.activeView);
    const isCompact = window.innerWidth <= 1180;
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

  let wsAnimTimer = null;
  function switchView(viewName, updateHash = true) {
    if (!["home", "library", "compare", "studio", "graph", "tech", "guide"].includes(viewName)) viewName = "home";
    const prevView = state.activeView;
    const isFull = isFullCanvasView(viewName);
    const enteringWs = isFullCanvasView(prevView) && !isFull;
    state.activeView = viewName;
    $$(".nav-tab").forEach((btn) => {
      const active = btn.dataset.view === viewName;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
    });
    $$(".view").forEach((sec) => {
      const isTarget = sec.id === `view-${viewName}`;
      sec.classList.toggle("active", isTarget);
    });
    if (enteringWs) {
      const shell = $("#app-shell");
      if (shell) {
        shell.classList.remove("entering-ws");
        void shell.offsetWidth;
        shell.classList.add("entering-ws");
        clearTimeout(wsAnimTimer);
        wsAnimTimer = setTimeout(() => shell.classList.remove("entering-ws"), 400);
      }
    }
    if (updateHash && window.location.hash !== `#${viewName}`) {
      history.replaceState(null, "", `#${viewName}`);
    }

    // Auto-manage right rail on wide analytical tabs below 1480px unless explicitly toggled by the user on a wide tab
    if (!isFull && window.innerWidth >= 1180) {
      const isWideTab = ["compare", "studio", "graph", "tech"].includes(viewName);
      if (isWideTab && window.innerWidth < 1480) {
        state.rightOpen = false;
      } else if (state.rightUserOverride !== null) {
        state.rightOpen = state.rightUserOverride;
      } else {
        state.rightOpen = false;
      }
      state.leftOpen = true;
    } else if (window.innerWidth < 1180) {
      state.leftOpen = false;
      state.rightOpen = false;
    }
    updateShellLayout();

    const stage = $("#center-stage");
    if (stage) stage.scrollTop = 0;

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
      resizeCanvas();
      if (reduced) {
        stop();
        wordIdx = 0;
        resetRotatorWords();
        drawFrame(0);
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
  async function fetchStatus(probe = false) {
    const resp = await fetch(`/api/status${probe ? "?probe=true" : ""}`);
    const data = await resp.json();
    state.status = data;
    const eng = data.engine;
    const pill = $("#open-config-btn");
    const apiIcon = $("#header-api-icon");
    const statusDot = $("#header-status-dot");
    const statusText = $("#header-status-text");
    pill.classList.remove("tone-green", "tone-blue", "tone-amber", "tone-neutral");
    if (eng.tone === "green") {
      pill.classList.add("tone-green");
      apiIcon?.classList.add("hidden");
      statusDot?.classList.remove("hidden");
      statusText.textContent = "本地模型";
      pill.title = eng.model_name ? `已连接本地模型：${eng.model_name}` : "已连接本地显卡模型";
    } else if (eng.tone === "blue") {
      pill.classList.add("tone-blue");
      apiIcon?.classList.add("hidden");
      statusDot?.classList.remove("hidden");
      statusText.textContent = "API 已连接";
      pill.title = eng.model_name ? `已接入在线 API：${eng.model_name}` : "已接入在线大模型 API";
    } else {
      pill.classList.add("tone-neutral");
      apiIcon?.classList.remove("hidden");
      statusDot?.classList.add("hidden");
      statusText.textContent = "模型 API";
      pill.title = "配置在线大模型 API 或本地推理接口";
    }

    const sel = $("#corpus-select");
    if (sel) {
      sel.innerHTML = data.corpus.available
        .map((c) => `<option value="${esc(c.key)}">${esc(c.key === "full" ? `SciERC 全量 (${c.count})` : `精选演示 (${c.count})`)}</option>`)
        .join("");
      sel.value = data.corpus.default;
    }

    $("#footer-runtime").textContent = `${data.server_backend} · ${eng.graph_backend} · 已存 ${data.library_count || 0} 篇论文`;
    $("#modal-diag").innerHTML =
      `当前状态：<strong>${esc(eng.label)}</strong><br/>${esc(eng.description)}<br/>` +
      `底层组件：${esc(data.server_backend)} ｜ ${esc(eng.graph_backend)} ｜ ${esc(eng.bm25_backend)}`;
  }

  const ENGINE_PRESETS = {
    auto: { mode: "auto", url: "http://127.0.0.1:8000/v1/chat/completions", model: "/root/autodl-tmp/models/Qwen2.5-7B-SciERC-Merged", key: "EMPTY" },
    demo: { mode: "demo", url: "http://127.0.0.1:8000/v1/chat/completions", model: "Demo Replay", key: "EMPTY" },
    vllm: { mode: "vllm", url: "http://127.0.0.1:8000/v1/chat/completions", model: "/root/autodl-tmp/models/Qwen2.5-7B-SciERC-Merged", key: "EMPTY" },
    qwen: { mode: "api", url: "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions", model: "qwen-plus", key: "" },
    modelscope: { mode: "api", url: "https://api-inference.modelscope.cn/v1/chat/completions", model: "Qwen/Qwen2.5-72B-Instruct", key: "" },
    deepseek: { mode: "api", url: "https://api.deepseek.com/v1/chat/completions", model: "deepseek-chat", key: "" },
  };

  function openConfigModal() {
    if (!state.status) return;
    const eng = state.status.engine;
    $("#cfg-mode").value = eng.configured_mode || "auto";
    $("#cfg-url").value = eng.api_url || "";
    $("#cfg-model").value = eng.model_name || "";
    $("#cfg-key").value = eng.api_key_masked || "";
    $("#cfg-test-msg").classList.add("hidden");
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
      box.className = `test-msg ${res.ok ? "ok" : "bad"}`;
      box.textContent = res.message || (res.ok ? "连接成功" : "连接失败");
    } catch (err) {
      box.className = "test-msg bad";
      box.textContent = `测试失败：${err.message}`;
    }
  }

  async function saveConfig() {
    const box = $("#cfg-test-msg");
    const resp = await fetch("/api/config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        mode: $("#cfg-mode").value,
        api_url: $("#cfg-url").value,
        api_key: $("#cfg-key").value || "EMPTY",
        model_name: $("#cfg-model").value,
      }),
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
    await fetchStatus(true);
    $("#config-modal").classList.add("hidden");
    showToast("运行模式已更新");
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

  function renderHomePapers() {
    const grid = $("#home-paper-grid");
    const tabsEl = $("#home-cat-tabs");
    if (!grid) return;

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
          <button class="home-paper-card ${selected ? "" : "unselected"}" data-open-paper="${esc(p.id)}" type="button">
            <span class="hpc-meta">[${i + 1}] ${esc(formatVenueYear(p.venue, p.year))}</span>
            ${headingHtml}
            <span class="hpc-sub">${esc(snippet.slice(0, 52))}</span>
          </button>`;
        })
        .join("");
    }
    grid.onclick = (e) => {
      if (e.target.closest("#home-card-add")) {
        openImportModal("upload");
        return;
      }
      const card = e.target.closest("[data-open-paper]");
      if (!card) return;
      state.activePaperId = card.dataset.openPaper;
      state.paperDetailMode = "card";
      state.rightOpen = false;
      state.rightUserOverride = false;
      renderLibraryList();
      renderReadingCard();
      switchView("library");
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
        return `
        <tr>
          <td class="mono" style="font-weight:700;color:#1e4388;">[${i + 1}]</td>
          <td>
            <div style="font-weight:700;color:#18181b;">${esc(p.title_zh || p.title)}</div>
            <div class="mono muted-text" style="font-size:11px;margin-top:2px;">${esc(formatVenueYear(p.venue, p.year))}</div>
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
  function switchGraphMode(mode) {
    const safeMode = mode === "single" ? "single" : "library";
    state.graphMode = safeMode;
    $$("#graph-mode-switcher .seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.gmode === safeMode));
    $("#scierc-controls")?.classList.add("hidden");
    $("#kg-workspace-pane").classList.toggle("hidden", safeMode === "single");
    $("#single-extract-pane").classList.toggle("hidden", safeMode !== "single");
    onEnterGraph();
  }

  async function onEnterGraph() {
    if (state.graphMode !== "single") {
      $("#kg-panel-title").textContent = "论文概念关系图谱";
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
      renderKgInspector(data);
      buildAndRenderGraph();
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
    $("#synthesis-box").textContent = data.summary?.synthesis_zh || "";

    const callout = $("#retry-callout");
    if (data.retry_triggered && data.retry_history?.length) {
      callout.classList.remove("hidden");
      callout.innerHTML = `<span><strong>自动改错已生效：</strong>拦下并修复 ${data.retry_history.length} 条异常。</span><button class="icon-btn" id="jump-audit-btn" type="button">看 Diff →</button>`;
      $("#jump-audit-btn").onclick = () => switchKgSubtab("audit");
    } else {
      callout.classList.add("hidden");
    }

    // Multi-hop paths (if present)
    const mh = $("#multihop-box");
    const paths = data.summary?.multi_hop_paths || [];
    if (paths.length) {
      mh.innerHTML = `<div class="multihop-card"><div class="multihop-head"><span>发现 ${paths.length} 条多步关联链</span><span style="font-size:10.5px;">点击高亮</span></div>${paths
        .map((p, pi) => {
          const segs = p.nodes.map((n, i) => (i < p.edges.length ? `<span class="hop-node">${esc(n)}</span><span class="hop-rel" style="color:${p.edges[i].color}">─${esc(p.edges[i].relation_zh)}→</span>` : `<span class="hop-node">${esc(n)}</span>`)).join("");
          return `<div class="hop-chain" data-pi="${pi}">${segs}</div>`;
        })
        .join("")}</div>`;
      mh.onclick = (e) => {
        const row = e.target.closest(".hop-chain");
        if (!row) return;
        const ids = paths[Number(row.dataset.pi)].edges.map((x) => x.id);
        state.selectedPathEdgeIds = state.selectedPathEdgeIds?.join(",") === ids.join(",") ? null : ids;
        state.selectedTripleId = null;
        state.selectedNode = null;
        applyGraphHighlight();
      };
    } else {
      mh.innerHTML = "";
    }

    renderRelFilterBar(getScopedGraphContext().triples);
    renderTripleCards();

    $("#docs-list").innerHTML = docs
      .map(
        (d) => `
      <div class="doc-card" id="kg-doc-${d.index}">
        <div class="doc-head">
          <span class="mono"><strong style="color:#1e4388;">[${d.index + 1}]</strong> ${esc(d.doc_id)} · ${esc(d.source)}</span>
        </div>
        <div class="doc-sent">${highlightSentenceHtml(d.clean, d.head_span, d.tail_span)}</div>
      </div>`
      )
      .join("");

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
    if (!keys.length) { bar.innerHTML = ""; return; }
    bar.innerHTML = [
      `<button class="filter-pill ${state.activeRelFilter === "ALL" ? "active" : ""}" data-rel="ALL" type="button">全部 (${triples.length})</button>`,
      ...keys.map((code) => {
        const m = relMeta(code);
        const active = state.activeRelFilter === code;
        const style = active ? `background:${m.color};border-color:${m.color};color:#fff;` : `color:${m.color};border-color:${m.border};background:${m.bg};`;
        return `<button class="filter-pill ${active ? "active" : ""}" data-rel="${esc(code)}" style="${style}" type="button">${esc(state.graphLang === "zh" ? m.zh : code)} (${counts[code]})</button>`;
      }),
    ].join("");
    bar.onclick = (e) => {
      const btn = e.target.closest(".filter-pill");
      if (!btn) return;
      state.activeRelFilter = btn.dataset.rel;
      state.selectedTripleId = null;
      state.selectedNode = null;
      state.selectedPathEdgeIds = null;
      renderRelFilterBar(getScopedGraphContext().triples);
      renderTripleCards();
      buildAndRenderGraph();
    };
  }

  function renderTripleCards() {
    const list = $("#triple-list");
    const triples = getFilteredTriples();
    list.innerHTML = triples
      .map(
        (t) => `
      <div class="triple-card ${state.selectedTripleId === t.id ? "selected" : ""}" data-tid="${esc(t.id)}">
        <div class="triple-row">
          <span class="ent-head-txt">${esc(t.head)}</span>
          ${relBadgeHtml(t.relation, state.graphLang === "zh" ? "both" : "en")}
          <span class="ent-tail-txt">${esc(t.tail)}</span>
        </div>
        <div class="triple-foot">
          <span class="mono">出处 ${(t.doc_indices || []).map((i) => `[${i + 1}]`).join(" ")}</span>
          <span>${t.recovered_by_retry ? `<span class="retry-fixed-tag">自动改错</span> ` : ""}<span class="pass-tag">✓ 已核对</span></span>
        </div>
      </div>`
      )
      .join("");
    list.onclick = (e) => {
      const card = e.target.closest(".triple-card");
      if (!card) return;
      selectTriple(state.selectedTripleId === card.dataset.tid ? null : card.dataset.tid);
    };
  }

  function selectTriple(tid) {
    state.selectedTripleId = tid;
    state.selectedNode = null;
    state.selectedPathEdgeIds = null;
    renderTripleCards();
    applyGraphHighlight();
    const dock = $("#evidence-dock");
    if (!tid || !state.kgPayload) {
      dock.innerHTML = `<span class="dock-hint">小提示：点击图中的任意<strong>概念方块</strong>或<strong>关系标签</strong>，这里会显示它来自哪篇论文。</span>`;
      return;
    }
    const tr = getFilteredTriples().find((x) => x.id === tid);
    const docIdx = tr?.doc_indices?.[0];
    const doc = state.kgPayload.docs?.[docIdx];
    if (!doc) return;
    dock.innerHTML = `<div class="dock-meta"><span>${relBadgeHtml(tr.relation, "both")} <span class="mono muted-text" style="margin-left:6px;">出处 [${docIdx + 1}] · ${esc(doc.source)}</span></span></div><div>${highlightSentenceHtml(doc.clean, doc.head_span, doc.tail_span)}</div>`;
  }

  function selectNode(nid) {
    state.selectedNode = state.selectedNode === nid ? null : nid;
    state.selectedTripleId = null;
    state.selectedPathEdgeIds = null;
    renderTripleCards();
    applyGraphHighlight();
    const dock = $("#evidence-dock");
    if (!state.selectedNode) {
      dock.innerHTML = `<span class="dock-hint">小提示：点击图中的任意<strong>概念方块</strong>或<strong>关系标签</strong>，这里会显示它来自哪篇论文。</span>`;
      return;
    }
    const hits = getFilteredTriples().filter((t) => t.head === nid || t.tail === nid);
    const doc = hits[0] ? state.kgPayload?.docs?.[hits[0].doc_indices[0]] : null;
    dock.innerHTML = `<div class="dock-meta"><span>概念 <strong>${esc(nid)}</strong> · 关联 <strong>${hits.length}</strong> 条关系</span></div><div>${doc ? highlightSentenceHtml(doc.clean, doc.head_span, doc.tail_span) : ""}</div>`;
  }

  // -------------------- Zero-Overlap Interactive SVG Knowledge Graph --------------------
  const KG_W = 780, KG_H = 460;

  function wrapEntityPill(label) {
    const clean = String(label || "").trim();
    if (clean.length <= 18) return { lines: [clean], w: Math.max(104, clean.length * 7.1 + 30), h: 34 };
    const words = clean.split(/\s+/);
    if (words.length === 1) {
      const shown = clean.length > 22 ? clean.slice(0, 21) + "…" : clean;
      return { lines: [shown], w: Math.max(118, shown.length * 7.0 + 28), h: 34 };
    }
    let bestSplit = 1, bestDiff = Infinity;
    for (let i = 1; i < words.length; i++) {
      const diff = Math.abs(words.slice(0, i).join(" ").length - words.slice(i).join(" ").length);
      if (diff < bestDiff) { bestDiff = diff; bestSplit = i; }
    }
    let l1 = words.slice(0, bestSplit).join(" "), l2 = words.slice(bestSplit).join(" ");
    if (l1.length > 22) l1 = l1.slice(0, 21) + "…";
    if (l2.length > 22) l2 = l2.slice(0, 21) + "…";
    return { lines: [l1, l2], w: Math.max(116, Math.min(182, Math.max(l1.length, l2.length) * 6.9 + 30)), h: 46 };
  }

  function computeForceLayout(nodes, edges) {
    const n = nodes.length;
    if (!n) return;
    const cx = KG_W / 2, cy = KG_H / 2;
    const rad = Math.min(KG_W, KG_H) * (n > 8 ? 0.62 : 0.42);
    nodes.forEach((nd, i) => {
      const a = (2 * Math.PI * i) / n - Math.PI / 2;
      nd.x = cx + rad * Math.cos(a) * 1.45;
      nd.y = cy + rad * Math.sin(a) * 1.15;
      nd.vx = 0; nd.vy = 0;
    });
    const nmap = new Map(nodes.map((x) => [x.id, x]));
    for (let step = 0; step < 240; step++) {
      const alpha = 1 - step / 240;
      for (let i = 0; i < n; i++) {
        for (let j = i + 1; j < n; j++) {
          const a = nodes[i], b = nodes[j];
          let dx = b.x - a.x, dy = b.y - a.y;
          if (Math.abs(dx) < 0.1 && Math.abs(dy) < 0.1) { dx = 1; dy = 0.6; }
          const dist = Math.hypot(dx, dy) || 1;
          const rep = 36000 / (dist * dist + 200);
          a.vx -= (dx / dist) * rep; a.vy -= (dy / dist) * rep;
          b.vx += (dx / dist) * rep; b.vy += (dy / dist) * rep;
          const minX = (a.w + b.w) / 2 + 54, minY = (a.h + b.h) / 2 + 54;
          if (Math.abs(dx) < minX && Math.abs(dy) < minY) {
            const ox = minX - Math.abs(dx), oy = minY - Math.abs(dy);
            if (ox < oy) { const p = ox * 0.28 * (dx >= 0 ? 1 : -1); a.x -= p; b.x += p; }
            else { const p = oy * 0.28 * (dy >= 0 ? 1 : -1); a.y -= p; b.y += p; }
          }
        }
      }
      for (const e of edges) {
        const s = nmap.get(e.source), t = nmap.get(e.target);
        if (!s || !t) continue;
        const dx = t.x - s.x, dy = t.y - s.y;
        const dist = Math.hypot(dx, dy) || 1;
        const pull = (dist - Math.max(245, (s.w + t.w) / 2 + 120)) * 0.03;
        s.vx += (dx / dist) * pull; s.vy += (dy / dist) * pull;
        t.vx -= (dx / dist) * pull; t.vy -= (dy / dist) * pull;
      }
      for (const nd of nodes) {
        nd.vx = (nd.vx + (cx - nd.x) * 0.008) * 0.72;
        nd.vy = (nd.vy + (cy - nd.y) * 0.011) * 0.72;
        nd.x += nd.vx * Math.max(0.15, alpha);
        nd.y += nd.vy * Math.max(0.15, alpha);
      }
    }
  }

  function computeLayeredLayout(nodes, edges) {
    if (!nodes.length) return;
    const indeg = new Map(nodes.map((n) => [n.id, 0]));
    const adj = new Map(nodes.map((n) => [n.id, []]));
    edges.forEach((e) => { indeg.set(e.target, (indeg.get(e.target) || 0) + 1); adj.get(e.source)?.push(e.target); });
    const layer = new Map(), q = [];
    nodes.forEach((n) => { if (!indeg.get(n.id)) { layer.set(n.id, 0); q.push(n.id); } });
    if (!q.length) { layer.set(nodes[0].id, 0); q.push(nodes[0].id); }
    let guard = 0;
    while (q.length && guard++ < 250) {
      const u = q.shift(), lu = layer.get(u) || 0;
      for (const v of adj.get(u) || []) {
        const cand = Math.min(lu + 1, 4);
        if (!layer.has(v) || layer.get(v) < cand) { layer.set(v, cand); q.push(v); }
      }
    }
    nodes.forEach((n) => { if (!layer.has(n.id)) layer.set(n.id, 1); });
    const cols = new Map();
    nodes.forEach((n) => { const l = layer.get(n.id); if (!cols.has(l)) cols.set(l, []); cols.get(l).push(n); });
    const sortedCols = Array.from(cols.keys()).sort((a, b) => a - b);
    const colMaxW = sortedCols.map((k) => Math.max(...cols.get(k).map((n) => n.w)));
    const gapX = state.graphLang === "zh" ? 115 : 145;
    let cx = 0;
    sortedCols.forEach((ck, ci) => {
      cx = ci === 0 ? colMaxW[0] / 2 : cx + colMaxW[ci - 1] / 2 + gapX + colMaxW[ci] / 2;
      const list = cols.get(ck).sort((a, b) => b.degree - a.degree);
      const yStep = 94;
      const sy = KG_H / 2 - ((list.length - 1) * yStep) / 2;
      list.forEach((nd, ri) => { nd.x = cx; nd.y = sy + ri * yStep; });
    });
  }

  function edgeGeometry(e, s, t, allNodes = []) {
    const dx = t.x - s.x, dy = t.y - s.y;
    const dist = Math.hypot(dx, dy) || 1;
    const nx = -dy / dist, ny = dx / dist;
    let bend = e.curveOffset;
    if (allNodes.length) {
      const hits = (b) => {
        const px = 0.5 * ((s.x + t.x) / 2) + 0.5 * ((s.x + t.x) / 2 + nx * b);
        const py = 0.5 * ((s.y + t.y) / 2) + 0.5 * ((s.y + t.y) / 2 + ny * b);
        return allNodes.some((nd) => nd.id !== s.id && nd.id !== t.id && Math.abs(px - nd.x) < nd.w / 2 + 44 && Math.abs(py - nd.y) < nd.h / 2 + 22);
      };
      if (hits(bend)) {
        for (const c of [-bend - 36, bend + 48, -bend - 78, bend + 84]) {
          if (!hits(c)) { bend = c; break; }
        }
      }
    }
    const cx = (s.x + t.x) / 2 + nx * bend, cy = (s.y + t.y) / 2 + ny * bend;
    const clip = (o, to, w, h, pad) => {
      const vx = to.x - o.x, vy = to.y - o.y;
      if (Math.abs(vx) < 0.001 && Math.abs(vy) < 0.001) return o;
      const k = Math.min(Math.abs(vx) > 0.001 ? (w / 2 + pad) / Math.abs(vx) : Infinity, Math.abs(vy) > 0.001 ? (h / 2 + pad) / Math.abs(vy) : Infinity, 0.48);
      return { x: o.x + vx * k, y: o.y + vy * k };
    };
    const p0 = clip(s, { x: cx, y: cy }, s.w, s.h, 2);
    const p1 = clip(t, { x: cx, y: cy }, t.w, t.h, 7);
    return {
      d: `M ${p0.x.toFixed(1)} ${p0.y.toFixed(1)} Q ${cx.toFixed(1)} ${cy.toFixed(1)} ${p1.x.toFixed(1)} ${p1.y.toFixed(1)}`,
      mx: 0.25 * p0.x + 0.5 * cx + 0.25 * p1.x,
      my: 0.25 * p0.y + 0.5 * cy + 0.25 * p1.y,
    };
  }

  function buildAndRenderGraph() {
    const triples = getFilteredTriples();
    const svg = $("#kg-svg");
    const emptyEl = $("#kg-empty");
    if (!triples.length) { svg.innerHTML = ""; emptyEl.classList.remove("hidden"); $("#graph-stats-sub").textContent = "0 概念 · 0 关系"; return; }
    emptyEl.classList.add("hidden");

    const nmap = new Map(), pairCnt = new Map();
    const ensure = (name, role) => {
      if (!nmap.has(name)) {
        const pill = wrapEntityPill(name);
        nmap.set(name, { id: name, fullName: name, ...pill, inDeg: 0, outDeg: 0, degree: 0, x: KG_W / 2, y: KG_H / 2 });
      }
      const nd = nmap.get(name);
      if (role === "head") nd.outDeg++; else nd.inDeg++;
      nd.degree++;
    };
    const edges = triples.map((t) => {
      ensure(t.head, "head"); ensure(t.tail, "tail");
      const pk = [t.head, t.tail].sort().join("||");
      const seq = pairCnt.get(pk) || 0; pairCnt.set(pk, seq + 1);
      return { id: t.id, source: t.head, target: t.tail, relation: t.relation, color: t.color, bg: t.bg, border: t.border, recovered: t.recovered_by_retry, pk, seq };
    });
    edges.forEach((e) => {
      const tot = pairCnt.get(e.pk) || 1;
      e.curveOffset = tot === 1 ? (state.graphLayout === "layered" ? 12 : 20) : (e.seq - (tot - 1) / 2) * 56;
    });
    const nodes = Array.from(nmap.values());
    if (state.graphLayout === "layered") computeLayeredLayout(nodes, edges);
    else computeForceLayout(nodes, edges);

    state.kgNodes = nodes; state.kgEdges = edges;
    const scopeCtx = getScopedGraphContext();
    const seedNodes = scopeCtx.seedNodes;
    $("#graph-stats-sub").textContent = scopeCtx.focusLabel
      ? `聚焦「${scopeCtx.focusLabel}」(1 跳) · ${nodes.length} 个概念 · ${edges.length} 条关系`
      : `${nodes.length} 个概念 · ${edges.length} 条关系 · 可拖拽 / 缩放 / 点击溯源`;

    const UI_FONT = '"Noto Sans SC", "Inter", "PingFang SC", "Microsoft YaHei UI", sans-serif';
    const MONO_FONT = '"Cascadia Code", "JetBrains Mono", "Consolas", ui-monospace, monospace';
    const KG_BG = "#f8fafc";

    svg.innerHTML = "";
    const defs = svgEl("defs");
    const dotPat = svgEl("pattern", { id: "kg-dot-grid", width: "18", height: "18", patternUnits: "userSpaceOnUse" });
    dotPat.appendChild(svgEl("circle", { cx: "9", cy: "9", r: "0.9", fill: "#cbd5e1" }));
    defs.appendChild(dotPat);

    const cols = new Map(edges.map((e) => [e.relation, relMeta(e.relation).color || e.color]));
    for (const [rel, color] of cols.entries()) {
      const mk = svgEl("marker", { id: `arrow-${rel}`, viewBox: "0 0 10 10", refX: "8.4", refY: "5", markerWidth: "5.8", markerHeight: "5.8", orient: "auto-start-reverse" });
      mk.appendChild(svgEl("path", { d: "M 0 1.4 L 9 5 L 0 8.6 z", fill: color }));
      defs.appendChild(mk);
    }
    svg.appendChild(defs);
    svg.appendChild(svgEl("rect", { width: KG_W, height: KG_H, fill: KG_BG }));
    svg.appendChild(svgEl("rect", { width: KG_W, height: KG_H, fill: "url(#kg-dot-grid)" }));

    const vp = svgEl("g", { id: "kg-viewport" });
    const eLayer = svgEl("g"), nLayer = svgEl("g");
    vp.append(eLayer, nLayer); svg.appendChild(vp);

    const placed = [];
    for (const e of edges) {
      const rm = relMeta(e.relation);
      const eColor = rm.color || e.color;
      const eBg = rm.bg || e.bg;
      const eBorder = rm.border || e.border;
      const s = nmap.get(e.source), t = nmap.get(e.target);
      const geom = edgeGeometry(e, s, t, nodes);
      const disp = state.graphLang === "zh" ? rm.zh : e.relation;
      let lblW = 16; for (const ch of disp) lblW += /[\u4e00-\u9fa5]/.test(ch) ? 10.6 : 6.2;
      lblW = Math.max(40, lblW);
      const lblH = 19;
      let lx = geom.mx, ly = geom.my;
      for (const pl of placed) {
        if (Math.abs(lx - pl.x) < (lblW + pl.w) / 2 + 5 && Math.abs(ly - pl.y) < lblH + 5) ly += ly >= pl.y ? lblH + 6 : -(lblH + 6);
      }
      placed.push({ x: lx, y: ly, w: lblW });

      const g = svgEl("g", { class: "kg-edge" });
      const hitPath = svgEl("path", { d: geom.d, fill: "none", stroke: "transparent", "stroke-width": 14 });
      const path = svgEl("path", { d: geom.d, fill: "none", stroke: eColor, "stroke-width": 1.45, "stroke-opacity": "0.86", "stroke-dasharray": e.recovered ? "5 3" : null, "marker-end": `url(#arrow-${e.relation})` });
      // Opaque canvas-colored halo mask keeps lines from slicing through label text
      const lblMask = svgEl("rect", { x: lx - lblW / 2 - 2.5, y: ly - lblH / 2 - 2, width: lblW + 5, height: lblH + 4, rx: 11.5, fill: KG_BG });
      const lblBg = svgEl("rect", { x: lx - lblW / 2, y: ly - lblH / 2, width: lblW, height: lblH, rx: 9.5, fill: eBg, stroke: eBorder, "stroke-width": 1 });
      const lblTxt = svgEl("text", { x: lx, y: ly + (state.graphLang === "zh" ? 3.5 : 3.1), "text-anchor": "middle", "font-size": state.graphLang === "zh" ? 10.2 : 9.2, "font-weight": 600, fill: eColor, "font-family": state.graphLang === "zh" ? UI_FONT : MONO_FONT }, disp);
      g.append(hitPath, path, lblMask, lblBg, lblTxt);
      g.onclick = (evt) => { evt.stopPropagation(); selectTriple(state.selectedTripleId === e.id ? null : e.id); };
      g.onmouseenter = (evt) => showTooltip(evt, `<strong>${esc(e.source)}</strong><br/>→ ${esc(rm.zh_full || rm.zh)} (${esc(e.relation)})<br/>→ <strong>${esc(e.target)}</strong>`);
      g.onmousemove = moveTooltip; g.onmouseleave = hideTooltip;
      e._els = { g, hitPath, path, lblMask, lblBg, lblTxt, lblW, lblH };
      eLayer.appendChild(g);
    }

    const maxDeg = Math.max(...nodes.map((n) => n.degree), 1);
    for (const nd of nodes) {
      const isHub = nd.degree >= 2 && nd.degree === maxDeg;
      const isNeighborOnly = seedNodes && !seedNodes.has(nd.id);
      const dotColor = isHub ? "#1e4388" : nd.inDeg === 0 ? "#1e4388" : nd.outDeg === 0 ? "#047857" : "#64748b";
      const nodeStroke = isHub ? "#1e4388" : isNeighborOnly ? "#cbd5e1" : seedNodes ? "#475569" : "#94a3b8";
      const nodeFill = isHub ? "rgba(30, 67, 136, 0.088)" : "#ffffff";
      const g = svgEl("g", { class: "kg-node", transform: `translate(${nd.x.toFixed(1)}, ${nd.y.toFixed(1)})` });
      // Opaque mask beneath tinted hub keeps edge strokes hidden behind node fill
      if (isHub) {
        g.appendChild(svgEl("rect", { x: -nd.w / 2, y: -nd.h / 2, width: nd.w, height: nd.h, rx: 6, fill: "#ffffff" }));
      }
      g.appendChild(svgEl("rect", { x: -nd.w / 2, y: -nd.h / 2, width: nd.w, height: nd.h, rx: 6, fill: nodeFill, stroke: nodeStroke, "stroke-width": isHub ? 1.65 : 1.15, "stroke-dasharray": isNeighborOnly ? "4 3" : null }));
      g.appendChild(svgEl("circle", { cx: -nd.w / 2 + 11.5, cy: 0, r: 3, fill: dotColor, opacity: isNeighborOnly ? "0.65" : "1" }));
      if (nd.lines.length === 1) {
        g.appendChild(svgEl("text", { x: 5, y: 3.8, "text-anchor": "middle", "font-size": 11.2, "font-weight": isHub ? 700 : 600, fill: "#0f172a", "font-family": UI_FONT }, nd.lines[0]));
      } else {
        const tx = svgEl("text", { x: 5, y: -3.8, "text-anchor": "middle", "font-size": 10.6, "font-weight": isHub ? 700 : 600, fill: "#0f172a", "font-family": UI_FONT });
        tx.appendChild(svgEl("tspan", { x: 5, dy: 0 }, nd.lines[0]));
        tx.appendChild(svgEl("tspan", { x: 5, dy: 13.8 }, nd.lines[1]));
        g.appendChild(tx);
      }
      let dragging = false, moved = false, sp = null, op = null;
      g.addEventListener("pointerdown", (evt) => { evt.stopPropagation(); dragging = true; moved = false; g.setPointerCapture(evt.pointerId); sp = clientToSvg(evt); op = { x: nd.x, y: nd.y }; });
      g.addEventListener("pointermove", (evt) => {
        if (!dragging) return;
        const c = clientToSvg(evt), dx = (c.x - sp.x) / state.kgTransform.scale, dy = (c.y - sp.y) / state.kgTransform.scale;
        if (Math.hypot(dx, dy) > 3) moved = true;
        nd.x = op.x + dx; nd.y = op.y + dy;
        g.setAttribute("transform", `translate(${nd.x.toFixed(1)}, ${nd.y.toFixed(1)})`);
        for (const e of edges) {
          if (e.source !== nd.id && e.target !== nd.id) continue;
          const gm = edgeGeometry(e, nmap.get(e.source), nmap.get(e.target), nodes);
          e._els.hitPath.setAttribute("d", gm.d); e._els.path.setAttribute("d", gm.d);
          e._els.lblMask.setAttribute("x", gm.mx - e._els.lblW / 2 - 2.5); e._els.lblMask.setAttribute("y", gm.my - e._els.lblH / 2 - 2);
          e._els.lblBg.setAttribute("x", gm.mx - e._els.lblW / 2); e._els.lblBg.setAttribute("y", gm.my - e._els.lblH / 2);
          e._els.lblTxt.setAttribute("x", gm.mx); e._els.lblTxt.setAttribute("y", gm.my + (state.graphLang === "zh" ? 3.5 : 3.1));
        }
      });
      g.addEventListener("pointerup", (evt) => { if (!dragging) return; dragging = false; try { g.releasePointerCapture(evt.pointerId); } catch (_) {} if (!moved) selectNode(nd.id); });
      g.onmouseenter = (evt) => showTooltip(evt, `<strong>${esc(nd.fullName)}</strong><br/>发出 ${nd.outDeg} · 指向 ${nd.inDeg}`);
      g.onmousemove = moveTooltip; g.onmouseleave = hideTooltip;
      nd._el = g; nLayer.appendChild(g);
    }

    svg.onclick = () => {
      if (state.selectedTripleId || state.selectedNode || state.selectedPathEdgeIds) {
        state.selectedTripleId = null; state.selectedNode = null; state.selectedPathEdgeIds = null;
        renderTripleCards(); applyGraphHighlight();
      }
    };
    fitKgToView();
    applyGraphHighlight();
  }

  function applyGraphHighlight() {
    const tid = state.selectedTripleId, nid = state.selectedNode, pids = state.selectedPathEdgeIds;
    if (!tid && !nid && !pids) {
      state.kgNodes.forEach((n) => n._el?.classList.remove("kg-dim"));
      state.kgEdges.forEach((e) => e._els?.g.classList.remove("kg-dim"));
      return;
    }
    const aN = new Set(), aE = new Set();
    if (pids?.length) {
      const ps = new Set(pids);
      state.kgEdges.forEach((e) => { if (ps.has(e.id)) { aE.add(e.id); aN.add(e.source); aN.add(e.target); } });
    } else if (tid) {
      const e = state.kgEdges.find((x) => x.id === tid);
      if (e) { aE.add(e.id); aN.add(e.source); aN.add(e.target); }
    } else if (nid) {
      aN.add(nid);
      state.kgEdges.forEach((e) => { if (e.source === nid || e.target === nid) { aE.add(e.id); aN.add(e.source); aN.add(e.target); } });
    }
    state.kgNodes.forEach((n) => n._el?.classList.toggle("kg-dim", !aN.has(n.id)));
    state.kgEdges.forEach((e) => e._els?.g.classList.toggle("kg-dim", !aE.has(e.id)));
  }

  function clientToSvg(evt) {
    const r = $("#kg-svg").getBoundingClientRect();
    return { x: ((evt.clientX - r.left) / Math.max(r.width, 1)) * KG_W, y: ((evt.clientY - r.top) / Math.max(r.height, 1)) * KG_H };
  }
  function applyKgTransform() {
    const vp = $("#kg-viewport");
    if (vp) vp.setAttribute("transform", `translate(${state.kgTransform.x.toFixed(1)}, ${state.kgTransform.y.toFixed(1)}) scale(${state.kgTransform.scale.toFixed(3)})`);
  }
  function fitKgToView() {
    if (!state.kgNodes.length) return;
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    state.kgNodes.forEach((n) => { minX = Math.min(minX, n.x - n.w / 2); maxX = Math.max(maxX, n.x + n.w / 2); minY = Math.min(minY, n.y - n.h / 2); maxY = Math.max(maxY, n.y + n.h / 2); });
    const pad = 34;
    const scale = Math.min(1.06, Math.max(0.32, Math.min(KG_W / Math.max(120, maxX - minX + pad * 2), KG_H / Math.max(120, maxY - minY + pad * 2))));
    state.kgTransform = { scale, x: KG_W / 2 - ((minX + maxX) / 2) * scale, y: KG_H / 2 - ((minY + maxY) / 2) * scale };
    applyKgTransform();
  }
  function zoomKg(f) {
    const os = state.kgTransform.scale, ns = Math.max(0.28, Math.min(2.2, os * f)), r = ns / os;
    state.kgTransform = { scale: ns, x: KG_W / 2 - (KG_W / 2 - state.kgTransform.x) * r, y: KG_H / 2 - (KG_H / 2 - state.kgTransform.y) * r };
    applyKgTransform();
  }
  function initKgPanZoom() {
    const svg = $("#kg-svg");
    let pan = false, ps = null, ot = null;
    svg.addEventListener("pointerdown", (e) => { if (e.target.closest(".kg-node") || e.target.closest(".kg-edge")) return; pan = true; ps = clientToSvg(e); ot = { ...state.kgTransform }; svg.setPointerCapture(e.pointerId); });
    svg.addEventListener("pointermove", (e) => { if (!pan) return; const c = clientToSvg(e); state.kgTransform.x = ot.x + (c.x - ps.x); state.kgTransform.y = ot.y + (c.y - ps.y); applyKgTransform(); });
    svg.addEventListener("pointerup", (e) => { if (!pan) return; pan = false; try { svg.releasePointerCapture(e.pointerId); } catch (_) {} });
    svg.addEventListener("wheel", (e) => { e.preventDefault(); zoomKg(e.deltaY < 0 ? 1.1 : 0.91); }, { passive: false });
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
    if (mk) { $("#live-marked-preview").innerHTML = highlightMarkedTextHtml(mk); $("#raw-sent-input").value = mk; }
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
      $("#ext-checks").innerHTML = ""; return;
    }
    verdict.className = `verdict-badge ${d.ok ? "ok" : "bad"}`;
    verdict.textContent = d.ok ? "✓ 三道质检全过" : "✕ 质检拦截异常";
    $("#ext-engine-meta").textContent = `${d.engine_used || "离线"} · ${d.ms ?? "--"} ms`;
    if (d.result?.head && d.result?.tail) {
      const rm = relMeta(d.result.relation);
      $("#ext-triple-visual").innerHTML = `<span class="tv-node head">${esc(d.result.head)}</span><span class="tv-arrow">${relBadgeHtml(d.result.relation, state.relMap[d.result.relation] ? "both" : "en")}<span class="mono">──────▶</span></span><span class="tv-node tail">${esc(d.result.tail)}</span>`;
      const ps = $("#ext-plain-sentence"); ps.classList.remove("hidden");
      ps.innerHTML = d.ok
        ? `<strong>大白话解读：</strong><span class="ent-head-txt">${esc(d.result.head)}</span> 与 <span class="ent-tail-txt">${esc(d.result.tail)}</span> 是<strong>「${esc(rm.zh_full || rm.zh)}」</strong>关系，且两词与原文一字不差。`
        : `<strong style="color:#b91c1c;">护栏已拦截：</strong>下方标红关未通过；在 LangGraph 自动流程中会退回重试。`;
    }
    const ch = d.audit?.checks || {};
    $("#ext-checks").innerHTML = ["json_schema", "relation_enum", "entity_grounding"].map((k) => ch[k] ? `<div class="check-row ${ch[k].ok ? "ok" : "bad"}"><span class="${ch[k].ok ? "gate-ok" : "gate-bad"}">${ch[k].ok ? "✓" : "✕"}</span><div><div class="check-title">${esc(ch[k].label)}</div><div class="check-detail">${esc(ch[k].detail)}</div></div></div>` : "").join("");
    state.lastExtractJson = d.result ? JSON.stringify(d.result, null, 2) : String(d.raw || "");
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
    eWrap.onclick = (e) => { const b = e.target.closest(".chip"); if (!b) return; $$("#extract-examples .chip").forEach((c) => c.classList.remove("active")); b.classList.add("active"); const ex = state.bench.extraction_examples[Number(b.dataset.i)]; $("#plain-sent-input").value = ex.plain; $("#head-ent-input").value = ex.head; $("#tail-ent-input").value = ex.tail; renderSuggestChips(); updateLivePreview(); runExtract(false); };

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

  // -------------------- Event Bindings & Bootstrap --------------------
  function bindEvents() {
    $("#brand-home").onclick = () => switchView("home");
    $$(".nav-tab").forEach((b) => (b.onclick = () => switchView(b.dataset.view)));
    document.body.addEventListener("click", (e) => { const g = e.target.closest("[data-goto]"); if (g) switchView(g.dataset.goto); });

    // Left / Right Collapsible Rail Toggles (Option A Shell)
    $("#btn-toggle-left").onclick = () => {
      state.leftOpen = !state.leftOpen;
      if (window.innerWidth <= 1180 && state.leftOpen) state.rightOpen = false;
      updateShellLayout();
    };
    $("#btn-toggle-right").onclick = () => {
      state.rightOpen = !state.rightOpen;
      if (window.innerWidth >= 1180) state.rightUserOverride = state.rightOpen;
      if (window.innerWidth <= 1180 && state.rightOpen) state.leftOpen = false;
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
    window.addEventListener("resize", () => updateShellLayout());

    // Command Stage Home (Option C Entry -> Drills into Option A Workspace)
    const submitHomePrompt = () => {
      const ta = $("#home-prompt-input");
      const text = (ta?.value || "").trim();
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
      state.chatScope = "selected";
      renderAgentScope();
      state.rightUserOverride = true;
      switchView("library");
      state.rightOpen = true;
      updateShellLayout();
      sendAgentChat(text, "selected");
    };
    $("#home-btn-send").onclick = submitHomePrompt;
    $("#home-prompt-input").onkeydown = (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        submitHomePrompt();
      }
    };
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
    $("#btn-send-chat").onclick = () => sendAgentChat();
    $("#chat-input").onkeydown = (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        sendAgentChat();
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
    $("#btn-open-proposal").onclick = () => openExportGenerator("proposal");
    $("#btn-open-slides").onclick = () => openExportGenerator("slides", "group_meeting");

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
          renderTripleCards();
          buildAndRenderGraph();
        }
      };
    }
    $("#layout-force").onclick = () => { state.graphLayout = "force"; $("#layout-force").classList.add("active"); $("#layout-layered").classList.remove("active"); buildAndRenderGraph(); };
    $("#layout-layered").onclick = () => { state.graphLayout = "layered"; $("#layout-layered").classList.add("active"); $("#layout-force").classList.remove("active"); buildAndRenderGraph(); };
    $("#lang-zh").onclick = () => { state.graphLang = "zh"; $("#lang-zh").classList.add("active"); $("#lang-en").classList.remove("active"); if (state.kgPayload) { renderRelFilterBar(getScopedGraphContext().triples); renderTripleCards(); buildAndRenderGraph(); } };
    $("#lang-en").onclick = () => { state.graphLang = "en"; $("#lang-en").classList.add("active"); $("#lang-zh").classList.remove("active"); if (state.kgPayload) { renderRelFilterBar(getScopedGraphContext().triples); renderTripleCards(); buildAndRenderGraph(); } };
    $("#kg-zoom-in").onclick = () => zoomKg(1.18);
    $("#kg-zoom-out").onclick = () => zoomKg(0.84);
    $("#kg-reset").onclick = fitKgToView;
    $("#kg-export-svg").onclick = () => { const c = $("#kg-svg").cloneNode(true); c.setAttribute("xmlns", SVG_NS); downloadBlob(c.outerHTML, "scigraph-kg.svg", "image/svg+xml;charset=utf-8"); };
    $("#kg-export-json").onclick = () => state.kgPayload && downloadBlob(JSON.stringify(state.kgPayload, null, 2), "scigraph-kg.json", "application/json;charset=utf-8");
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

    // Engine Config modal
    $("#open-config-btn").onclick = openConfigModal;
    $("#close-config-btn").onclick = () => $("#config-modal").classList.add("hidden");
    $("#btn-cancel-cfg").onclick = () => $("#config-modal").classList.add("hidden");
    $("#config-modal").onclick = (e) => { if (e.target.id === "config-modal") $("#config-modal").classList.add("hidden"); };
    $$(".preset-opt").forEach((b) => (b.onclick = () => { const p = ENGINE_PRESETS[b.dataset.preset]; if (!p) return; $("#cfg-mode").value = p.mode; $("#cfg-url").value = p.url; $("#cfg-model").value = p.model; $("#cfg-key").value = p.key; $("#cfg-test-msg").classList.add("hidden"); }));
    $("#btn-test-conn").onclick = testConnection;
    $("#btn-save-cfg").onclick = saveConfig;

    document.addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        if (state.activeView === "home") {
          $("#home-prompt-input")?.focus();
        } else {
          if (state.activeView === "guide") switchView("library");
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
      if (homeCnt) homeCnt.textContent = `${state.enabledTools.size} 工具已就绪`;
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

  function renderChatThread() {
    const box = $("#chat-thread");
    if (!box) return;
    const memPill = $("#chat-mem-pill");
    if (memPill) {
      memPill.textContent = state.chatTurnCount > 0 ? `会话记忆 ${state.chatTurnCount} 轮` : "Ctrl+K 随时呼出";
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
        const traceHtml = steps.length
          ? `<details class="trace-box">
              <summary title="${stepLabels}">
                <span class="trace-dot ${allOk ? "" : "warn"}" aria-hidden="true"></span>
                <span class="trace-summary-text">已完成 ${steps.length} 步调用 · ${stepLabels}</span>
                <svg class="trace-chev" viewBox="0 0 24 24" width="12.5" height="12.5" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="9 18 15 12 9 6"/></svg>
              </summary>
              <div class="trace-steps">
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
        <div class="chat-msg assistant" data-mi="${mi}">
          <div class="chat-bubble">
            ${traceHtml}
            <div class="md-body">${renderSimpleMarkdown(m.content, true)}</div>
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

  async function sendAgentChat(presetText = null, scopeOverride = null) {
    if (scopeOverride === "current" || scopeOverride === "selected") {
      state.chatScope = scopeOverride;
      renderAgentScope();
    }
    const inp = $("#chat-input");
    const msg = (presetText !== null ? presetText : inp.value).trim();
    if (!msg) return;
    inp.value = "";
    const btn = $("#btn-send-chat");
    btn.disabled = true;
    btn.textContent = "思考中...";
    state.chatMessages.push({ role: "user", content: msg });
    renderChatThread();

    try {
      const resp = await fetch("/api/agent/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message: msg,
          session_id: state.chatSessionId || undefined,
          paper_ids: getAgentScopePapers().map((p) => p.id),
          enabled_tools: Array.from(state.enabledTools),
        }),
      });
      const res = await resp.json();
      if (!res.ok) {
        state.chatMessages.push({ role: "assistant", content: `执行失败：${res.error || "未知错误"}`, steps: [], engine_used: "提示", ms: 0 });
        renderChatThread();
        return;
      }
      state.chatSessionId = res.session_id || state.chatSessionId;
      state.chatTurnCount = res.turn || state.chatTurnCount + 1;
      state.chatMessages.push({
        role: "assistant",
        content: res.answer_md,
        steps: res.steps || [],
        evidences: res.evidences || [],
        arxiv_candidates: res.arxiv_candidates || [],
        artifacts: res.artifacts || [],
        extracted_triple: res.extracted_triple || null,
        engine_used: res.engine_used,
        ms: res.ms,
      });
      renderChatThread();
      renderChatEvidences(res.evidences || []);
      const badge = $("#chat-cite-badge");
      const hint = $("#chat-cite-hint");
      if (res.citation_check?.cited?.length) {
        badge.classList.remove("hidden", "ok", "bad", "neutral");
        badge.classList.add(res.citation_check.ok ? "ok" : "bad");
        badge.textContent = res.citation_check.ok
          ? `引用核验通过 (${res.citation_check.valid.length} 篇)`
          : `越界引用 [${res.citation_check.invalid.join(",")}]`;
        hint?.classList.add("hidden");
      } else {
        badge.classList.add("hidden");
        hint?.classList.remove("hidden");
      }
    } catch (err) {
      state.chatMessages.push({ role: "assistant", content: `请求异常：${err.message}`, steps: [], engine_used: "错误", ms: 0 });
      renderChatThread();
    } finally {
      btn.disabled = false;
      btn.textContent = "发送";
    }
  }

  async function resetAgentChat() {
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

    const hv = (window.location.hash || "").replace("#", "");
    switchView(hv || "home", false);
  }

  init().catch((err) => console.error("SciGraph v3.0 init failed:", err));
})();
