# SciGraph v4.0 · Design System (`DESIGN.md`)

> Aesthetic direction: **Swiss Slate & Oxford** (方案 3) paired with **Editorial Serif Display + Clean Sans UI** (F1) and a **Document-Stream Research Agent Dock** (A1). Zero external CDN dependencies; fast offline and ModelScope Studio rendering via installed local/system fonts.

## 1. Visual Principles
- **Clarity over chrome**: Quiet `#FFFFFF` reading surfaces, cool titanium-slate secondary zones (`#F3F5F8` / `#F8F9FB`), and crisp `1px` hairline dividers (`#E1E5EC`). Avoid nested card-inside-card stacks, eyebrow kicker labels, one-sided bars on rounded boxes, and decorative status clutter.
- **Single disciplined accent**: Reserve **Oxford Blue (`#1E4388`)** exclusively for active navigation/category underlines, primary analytical CTAs, inline citation chips (`[1]`), links, and the subtle rotating hero keyword. Primary command actions (`开始分析`, `发送`, active segmented toggles) anchor on deep steel ink (`#0F172A`).
- **Reading first**: Opening a paper from Home collapses the right Agent rail by default so the centered reading sheet breathes across two balanced columns. Expanding the Agent rail triggers a CSS container query (`@container center-stage (max-width: 740px)`) that drops the grid smoothly to a single column.
- **Honest verification cues**: Grounding and hypothesis states distinguish verified passes (`#047857`), unmeasured goals / terms needing human verification (`#B45309`, e.g. `待验证目标` / `! 待复核`), and genuine schema/enum rejections (`#B91C1C`).

## 2. Color Tokens (`static/styles.css :root`)

| Role | Token | Value | Usage |
| :--- | :--- | :--- | :--- |
| Canvas (Primary) | `--surface` | `#FFFFFF` | Home, reading sheet, guide page, document-stream Agent thread, modals |
| Surface (Tinted) | `--surface-tint` | `#F8F9FB` | Left paper library rail, resting Home cards, table headers |
| Canvas (Secondary) | `--bg` | `#F3F5F8` | Analytical views (`创新点挖掘`, `关系图谱`, `技术实测`), user message block |
| Interactive Hover | `--bg-subtle` | `#E7EBF1` | Quiet icon buttons, menu hover rows, ghost toggles |
| Border (Hairline) | `--border` | `#E1E5EC` | Topbar divider, card strokes, table lines, Agent footer divider |
| Border (Strong) | `--border-strong` | `#C8CFDB` | Composer outer edge, secondary inputs, keyboard badges |
| Ink (Primary) | `--ink` | `#0F172A` | Headings, active tabs, short paper names, command CTA fill |
| Ink (Secondary) | `--ink-secondary` | `#364152` | Body paragraphs, table cells, secondary button text |
| Ink (Muted) | `--ink-muted` | `#667085` | Inactive tabs, placeholders, helper metadata, icon strokes |
| Ink (Faint) | `--ink-faint` | `#98A2B3` | Disabled hints, subtle dividers |
| Accent (Primary) | `--primary` | `#1E4388` | Oxford/Prussian blue (**9.4:1** contrast on `#FFFFFF`) |
| Accent (Hover) | `--primary-hover` | `#16346B` | Primary button hover, strong summary accent |
| Accent (Tint) | `--primary-bg` | `#EEF3FA` | Active paper highlight, TL;DR callout fill, scope pill, citation chip |
| Accent (Border) | `--primary-border` | `#C1D1EA` | Full border for tinted TL;DR box, active scope pill, active card |
| Semantic Positive | `--emerald` | `#047857` | Verified checks, core strengths (`bg #ECFDF5`, `border #A7F3D0`) |
| Semantic Caution | `--amber` | `#B45309` | Pending targets, review items, limitations (`bg #FFFBEB`, `border #FDE68A`) |
| Semantic Negative | `--crimson` | `#B91C1C` | Hard verification rejections, comparison contrast (`bg #FEF2F2`, `border #FECACA`) |

## 3. Typography (Zero-CDN Stack)
- **Display & Reading Titles (`--font-display`)**:
  `Georgia, "Source Han Serif CN", "Source Han Serif SC", "Noto Serif SC", "Songti SC", "STSong", serif`
  - Used for `.home-title` (`clamp(25px, 2.95vw, 34px)`, weight `600`, tracking `-0.015em`), `.doc-title-zh` (`25px`, weight `600`), `.guide-title` (`27px`, weight `600`), and `.view-title` (`22px`, weight `600`).
- **UI & Body Prose (`--font-sans`)**:
  `"Inter", "Noto Sans SC", "HarmonyOS Sans SC", "PingFang SC", "Microsoft YaHei UI", "Segoe UI", system-ui, -apple-system, sans-serif`
  - Prioritizes installed `Noto Sans SC` over legacy `Microsoft YaHei UI` on Windows while keeping native `PingFang SC` on macOS.
  - Reading sheet & guide body copy: `14px`–`14.5px`, line-height `1.72`–`1.78`.
  - Agent document-stream prose: `13.5px`, line-height `1.74`.
- **Code, Citations & Data (`--font-mono`)**:
  `"JetBrains Mono", "Cascadia Code", "Fira Code", "Consolas", ui-monospace, SFMono-Regular, monospace`
  - Apply `font-variant-numeric: tabular-nums` to numeric counts, step indexes, latency notes, and benchmark tables.

## 4. Layout & Surface Geometry
- **Topbar**: Sticky single-row `48px`, left brand (`SciGraph v4.0`) + workspace rail toggle, dead-centered 7 underline tabs (`首页`, `论文速读`, `论文对比`, `创新点挖掘`, `关系图谱`, `技术实测`, `使用指南`), right neutral `模型 API` trigger + `Agent` toggle.
- **Full-canvas views** (`#view-home`, `#view-guide`): Side rails hidden (`0 / 1fr / 0`). Home centers the dynamic knowledge-graph constellation (`#home-canvas`, slate `100,116,139` + Oxford `30,67,136` + emerald `4,120,87`), ultra-soft dual top radial glow, baseline-aligned rotating keyword headline (`inline-grid` + `overflow: clip`), calm composer (no inner focus box on click), lossless auto-category underline bar with right-aligned `示例库` popover + `+ 导入`, and a clean 5-column short-name card row.
- **Workspace shell**: Collapsible left paper library rail (`256px`, header count + quiet `+` icon, no redundant bulky import buttons), scrollable `@container` main canvas, collapsible right Agent dock (`364px`, defaults closed when entering reading view; slide-over drawers below `1180px`).
- **Document-stream Agent dock**: Pure `#FFFFFF` thread; empty state shows centered intro + 4 dynamic hairline prompt rows (no overflowing bottom chip bar); active turns use a soft `#F3F5F8` rounded block for user input, borderless full-width Markdown flow for assistant answers, a compact single-line collapsible tool-trace `<details>` row, and an explicit footer scope toggle (`当前 · <简称>` / `已选 N 篇`).
- **Radii & Elevation**: Small controls `6px`–`7px`, cards & popovers `10px`, Home composer `14px`–`15px`. Shadows use soft slate tint `rgba(15, 23, 42, 0.04 / 0.06 / 0.11)`.

## 5. Diagrams & Data Visualization (`diagram-design` · D1 Editorial Blueprint)
- **Tinted fill + hairline stroke**: Bars, architecture focal nodes, memory ruler segments, and focal knowledge-graph hubs use `8%–15%` tinted fills paired with crisp `1.1px–1.65px` matching hairline strokes and zero drop shadows.
- **Single focal accent**: Reserve strong color strictly for the takeaway series or node (e.g., in the 974-sentence latency bar chart, only `高速瘦身版 13.8 s` uses emerald tint/stroke while baseline & unmerged bars recede to muted slate `rgba(100, 116, 139, 0.13)`).
- **Architecture schematic**: Rendered as inline SVG with dashed rounded tier boundaries, opaque `#FFFFFF` masked labels, orthogonal connectors drawn behind nodes, and a dashed rounded-orthogonal (`r=8`) Selective Reflection Retry loop linking verification failure back to vLLM FP8 inference. Interactive stage clicks sync with the 4-perspective focus switcher.
- **Line & bar craft**: Cool faint gridlines `rgba(15, 23, 42, 0.07)` (baseline `rgba(15, 23, 42, 0.24)`), zero warm-beige leftovers; focal line carries solid dots (`r=3.5`), optional soft area fill on throughput, and direct right-end value labels with collision separation plus halo-masked baseline labels.
- **Concept knowledge graph (G1 Full-Canvas Clustered Map)**: Full-width `#F8FAFC` dot-grid board with a single calm hairline toolbar (`全部 / 当前篇`, monochrome dot-indicated relation filters, 3-state `中文 / 对照 / EN` bilingual switch defaulting to `对照`, and on-demand `清单与核对` slide-over drawer; developer-only `存 SVG` / `JSON` buttons removed). Disconnected subgraphs are arranged via semantic 3-tier layout and aspect-optimized shelf packing inside soft dashed theme regions with dynamic `ResizeObserver` viewport fitting (zero edge clipping). Clicking a node or edge reveals a bottom-left frosted bilingual focus card (term gloss, clickable neighbor links, `定位原文`, `问 AI 讲透它`); zoom controls (`− / 居中 / +`) stay tucked in a translucent bottom-right capsule alongside native pointer-centered wheel zoom.

## 6. Motion & Accessibility

- **View & rail entrances**: GPU-composited glide (`viewGlideIn`, `railGlideLeft`, `railGlideRight`) using `cubic-bezier(0.16, 1, 0.3, 1)` rather than reflowing CSS grid column widths.
- **Hero ambient lifecycle**: `#home-canvas` `requestAnimationFrame` loop and 2.8s keyword rotator automatically pause off-home and when `document.hidden === true`; under `prefers-reduced-motion: reduce`, animations collapse and the constellation renders a single static frame.
- **Focus & keyboard**: Visible `:focus-visible` outline in `--primary` for buttons and navigation; borderless nested composer `<textarea>` inputs suppress duplicate inner focus rectangles. Shortcuts: `Ctrl+K` (focus Home input or Agent), `Enter` (send), `Shift+Enter` (newline), `Esc` (close modals and popovers).
