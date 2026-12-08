import json
import os
import time
import sys
import requests
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from sci_agent import agent, VLLM_URL, MODEL_NAME, VALID_RELS

app = FastAPI(title="Sci-LLM-Assistant Pro")

# 支持无缝切换：有 4090 走本地 vLLM FP8，无卡时可通过环境变量切云端 OpenAI 兼容 API
API_URL = os.getenv("SCI_API_URL", VLLM_URL)
API_KEY = os.getenv("SCI_API_KEY", "EMPTY")
ACTIVE_MODEL = os.getenv("SCI_MODEL_NAME", MODEL_NAME)

class QueryReq(BaseModel):
    query: str

class ExtractReq(BaseModel):
    sentence: str

@app.post("/api/agent")
def api_agent(req: QueryReq):
    t0 = time.perf_counter()
    res = agent.invoke({
        "query": req.query.strip(), "retrieved_docs": [], "raw_extractions": [],
        "verified_triples": [], "errors": [], "retry_count": 0, "trajectory": []
    })
    total_ms = round((time.perf_counter() - t0) * 1000, 1)
    return {
        "total_ms": total_ms,
        "trajectory": res["trajectory"],
        "triples": res["verified_triples"],
        "docs": [d["input"].replace("Sentence: ", "") for d in res["retrieved_docs"]],
        "errors": res["errors"],
        "retry_count": res["retry_count"],
    }

@app.post("/api/extract")
def api_extract(req: ExtractReq):
    sys_prompt = (
        "You are a scientific literature relation extraction assistant. "
        "In the given scientific sentence, the head entity is marked with [[ ... ]] and the tail entity is marked with << ... >>. "
        "Classify the semantic relation from the head entity to the tail entity into EXACTLY ONE of the 7 types: "
        "USED-FOR, COMPARE, PART-OF, HYPONYM-OF, FEATURE-OF, CONJUNCTION, EVALUATE-FOR. "
        'Strict rules: 1) Output ONLY a valid JSON object with keys "head", "tail", "relation"; '
        '2) "head" and "tail" MUST exactly match the marked entities without hallucination; '
        "3) Do NOT output any explanation or markdown code fences."
    )
    t0 = time.perf_counter()
    headers = {"Authorization": f"Bearer {API_KEY}"} if API_KEY != "EMPTY" else {}
    resp = requests.post(
        API_URL,
        headers=headers,
        json={
            "model": ACTIVE_MODEL,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": f"Sentence: {req.sentence.strip()}"},
            ],
            "max_tokens": 96,
            "temperature": 0.0,
        },
        timeout=60,
    ).json()
    ms = round((time.perf_counter() - t0) * 1000, 1)
    raw = resp["choices"][0]["message"]["content"].strip()
    try:
        obj = json.loads(raw)
        ok_rel = str(obj.get("relation", "")).upper() in VALID_RELS
        ok_ent = obj.get("head", "") in req.sentence and obj.get("tail", "") in req.sentence
        return {"ok": ok_rel and ok_ent, "ms": ms, "result": obj, "raw": raw}
    except Exception as e:
        return {"ok": False, "ms": ms, "result": None, "raw": raw, "error": str(e)}

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>SciGraph AI · 科研文献智能抽取与知识图谱平台</title>
<script src="https://cdn.jsdelivr.net/npm/echarts@5.5.0/dist/echarts.min.js"></script>
<style>
  :root {
    --bg: #0b1120; --panel: #111827; --card: #1e293b; --border: #334155;
    --text: #f1f5f9; --muted: #94a3b8; --accent: #38bdf8; --green: #34d399; --purple: #a78bfa;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: var(--bg); color: var(--text); font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; min-height: 100vh; }
  header {
    display: flex; justify-content: space-between; align-items: center;
    padding: 16px 28px; background: rgba(17,24,39,0.9); border-bottom: 1px solid var(--border);
    backdrop-filter: blur(10px); position: sticky; top: 0; z-index: 20;
  }
  .brand { display: flex; align-items: center; gap: 12px; }
  .logo { width: 36px; height: 36px; border-radius: 10px; background: linear-gradient(135deg, #38bdf8, #818cf8); display: grid; place-items: center; font-weight: 800; font-size: 18px; color: #0f172a; }
  .brand h1 { font-size: 18px; font-weight: 700; letter-spacing: 0.3px; }
  .brand span { font-size: 12px; color: var(--muted); display: block; }
  .status-pill { display: flex; align-items: center; gap: 8px; background: rgba(52,211,153,0.12); border: 1px solid rgba(52,211,153,0.35); color: var(--green); padding: 6px 14px; border-radius: 999px; font-size: 12px; font-weight: 600; }
  .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--green); box-shadow: 0 0 8px var(--green); }
  .tabs { display: flex; gap: 8px; padding: 18px 28px 0; border-bottom: 1px solid var(--border); }
  .tab { padding: 10px 18px; cursor: pointer; font-size: 14px; font-weight: 600; color: var(--muted); border-bottom: 2px solid transparent; transition: 0.2s; }
  .tab.active { color: var(--accent); border-bottom-color: var(--accent); }
  .container { max-width: 1360px; margin: 0 auto; padding: 22px 28px; }
  .view { display: none; }
  .view.active { display: block; }
  .search-bar { display: flex; gap: 12px; margin-bottom: 14px; }
  input, textarea {
    width: 100%; background: var(--panel); border: 1px solid var(--border); color: var(--text);
    padding: 12px 16px; border-radius: 10px; font-size: 14px; outline: none; transition: 0.2s;
  }
  input:focus, textarea:focus { border-color: var(--accent); box-shadow: 0 0 0 3px rgba(56,189,248,0.15); }
  button {
    background: linear-gradient(135deg, #0284c7, #6366f1); color: #fff; border: none;
    padding: 12px 22px; border-radius: 10px; font-size: 14px; font-weight: 600; cursor: pointer; white-space: nowrap; transition: 0.2s;
  }
  button:hover { opacity: 0.92; transform: translateY(-1px); }
  .chips { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 20px; }
  .chip { background: var(--card); border: 1px solid var(--border); color: var(--muted); padding: 5px 12px; border-radius: 999px; font-size: 12px; cursor: pointer; transition: 0.15s; }
  .chip:hover { color: var(--text); border-color: var(--accent); }
  .pipeline { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 20px; }
  .step-card { background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 14px; position: relative; }
  .step-card.done { border-color: rgba(52,211,153,0.45); background: rgba(16,185,129,0.06); }
  .step-title { font-size: 13px; font-weight: 700; color: var(--accent); margin-bottom: 4px; }
  .step-desc { font-size: 12px; color: var(--muted); }
  .grid-2 { display: grid; grid-template-columns: 1.45fr 1fr; gap: 18px; }
  .panel { background: var(--panel); border: 1px solid var(--border); border-radius: 14px; padding: 18px; }
  .panel h3 { font-size: 15px; margin-bottom: 14px; display: flex; justify-content: space-between; align-items: center; }
  #kg-chart { width: 100%; height: 420px; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { text-align: left; padding: 10px 8px; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); font-weight: 600; }
  .badge { display: inline-block; padding: 3px 9px; border-radius: 999px; font-size: 11px; font-weight: 700; color: #fff; }
  pre { background: #020617; border: 1px solid var(--border); padding: 14px; border-radius: 10px; font-size: 13px; overflow-x: auto; color: #7dd3fc; }
  .kpi-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 20px; }
  .kpi { background: var(--panel); border: 1px solid var(--border); border-radius: 14px; padding: 18px; }
  .kpi .val { font-size: 28px; font-weight: 800; background: linear-gradient(90deg, #38bdf8, #34d399); -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin: 6px 0; }
  .kpi .lbl { font-size: 12px; color: var(--muted); }
  .doc-item { background: var(--card); border-radius: 8px; padding: 10px 12px; font-size: 12px; color: #cbd5e1; margin-top: 8px; line-height: 1.5; }
</style>
</head>
<body>
<header>
  <div class="brand">
    <div class="logo">SG</div>
    <div>
      <h1>SciGraph AI · 科研文献智能分析 Agent</h1>
      <span>Qwen2.5-7B LoRA SFT (Merged) · vLLM FP8 · LangGraph Reflection Pipeline</span>
    </div>
  </div>
  <div class="status-pill"><span class="dot"></span>vLLM FP8 Engine Online · RTX 4090</div>
</header>

<div class="tabs">
  <div class="tab active" onclick="switchTab(0)">🕸️ 科研 Agent 与知识图谱</div>
  <div class="tab" onclick="switchTab(1)">⚡ 论文句子实时抽取</div>
  <div class="tab" onclick="switchTab(2)">📊 微调与 FP8 压测大屏</div>
</div>

<div class="container">
  <!-- View 1: Agent & KG -->
  <div class="view active" id="view-0">
    <div class="search-bar">
      <input id="query-input" value="visual tracking object structure particle filter" placeholder="输入英文科研主题或关键词..." />
      <button id="btn-agent" onclick="runAgent()">🚀 运行 LangGraph Agent</button>
    </div>
    <div class="chips">
      <span class="chip" onclick="setQuery('visual tracking object structure particle filter')">示例 1：目标跟踪与粒子滤波</span>
      <span class="chip" onclick="setQuery('neural network machine translation accuracy evaluation')">示例 2：机器翻译与评测指标</span>
      <span class="chip" onclick="setQuery('speech recognition acoustic model language')">示例 3：语音识别与声学模型</span>
      <span class="chip" onclick="setQuery('image segmentation feature extraction deep learning')">示例 4：图像分割与特征提取</span>
    </div>

    <div class="pipeline" id="pipeline">
      <div class="step-card" id="st-0"><div class="step-title">① Retrieve · BM25 文献召回</div><div class="step-desc">等待运行...</div></div>
      <div class="step-card" id="st-1"><div class="step-title">② Extract · vLLM FP8 专家抽取</div><div class="step-desc">等待运行...</div></div>
      <div class="step-card" id="st-2"><div class="step-title">③ Verify · JSON 与防幻觉自检</div><div class="step-desc">等待运行...</div></div>
      <div class="step-card" id="st-3"><div class="step-title">④ Report · 知识图谱构建</div><div class="step-desc">等待运行...</div></div>
    </div>

    <div class="grid-2">
      <div class="panel">
        <h3>交互式科研知识图谱 <span style="font-size:12px;color:var(--muted);font-weight:400;">（支持拖拽节点与滚轮缩放）</span></h3>
        <div id="kg-chart"></div>
      </div>
      <div class="panel">
        <h3>结构化科研三元组 <span id="latency-tag" style="font-size:12px;color:var(--green);"></span></h3>
        <table>
          <thead><tr><th>Head 实体</th><th>关系</th><th>Tail 实体</th></tr></thead>
          <tbody id="triple-tbody"><tr><td colspan="3" style="color:var(--muted);">点击上方按钮启动 Agent...</td></tr></tbody>
        </table>
        <h3 style="margin-top:18px;">召回的原始论文片段</h3>
        <div id="docs-box"></div>
      </div>
    </div>
  </div>

  <!-- View 2: Single Extraction -->
  <div class="view" id="view-1">
    <div class="panel" style="margin-bottom:18px;">
      <h3>输入带 [[头实体]] 与 &lt;&lt;尾实体&gt;&gt; 标记的英文科研句子</h3>
      <textarea id="sent-input" rows="3">In this paper, we propose [[ MWC-Net ]] to improve &lt;&lt; hyperspectral image compression &gt;&gt; performance.</textarea>
      <div style="margin-top:12px;display:flex;gap:12px;align-items:center;">
        <button onclick="runExtract()">⚡ 调用 vLLM FP8 专家模型抽取</button>
        <span id="ext-status" style="font-size:13px;color:var(--green);"></span>
      </div>
    </div>
    <div class="panel">
      <h3>严格 JSON 输出与防幻觉校验结果</h3>
      <pre id="ext-json">{ "status": "等待输入..." }</pre>
    </div>
  </div>

  <!-- View 3: Benchmark Dashboard -->
  <div class="view" id="view-2">
    <div class="kpi-grid">
      <div class="kpi"><div class="lbl">科研关系 Macro-F1（全量 974 条）</div><div class="val">82.97%</div><div class="lbl">较基座 36.70% 提升 +46.27%</div></div>
      <div class="kpi"><div class="lbl">实体零幻觉率（Entity Exact）</div><div class="val">99.90%</div><div class="lbl">较基座 79.16% 提升 +20.74%</div></div>
      <div class="kpi"><div class="lbl">vLLM FP8 32 并发吞吐</div><div class="val">2,380.8</div><div class="lbl">tokens/s（原生 65.6× / BF16 +46.4%）</div></div>
      <div class="kpi"><div class="lbl">FP8 权重量化显存节省</div><div class="val">-43.0%</div><div class="lbl">14.33 GiB → 8.17 GiB（精度零掉点）</div></div>
    </div>
    <div class="grid-2">
      <div class="panel"><h3>LoRA SFT 消融与 FP8 精度对比 (%)</h3><div id="chart-acc" style="width:100%;height:340px;"></div></div>
      <div class="panel"><h3>vLLM BF16 vs FP8 并发吞吐扩展曲线 (tokens/s)</h3><div id="chart-thr" style="width:100%;height:340px;"></div></div>
    </div>
  </div>
</div>

<script>
const REL_COLORS = {
  "USED-FOR": "#0284c7", "COMPARE": "#dc2626", "PART-OF": "#7c3aed",
  "HYPONYM-OF": "#059669", "FEATURE-OF": "#d97706", "CONJUNCTION": "#0891b2", "EVALUATE-FOR": "#db2777"
};
let kgChart = echarts.init(document.getElementById('kg-chart'));
let chartsInited = false;

function switchTab(idx) {
  document.querySelectorAll('.tab').forEach((el, i) => el.classList.toggle('active', i === idx));
  document.querySelectorAll('.view').forEach((el, i) => el.classList.toggle('active', i === idx));
  if (idx === 0) kgChart.resize();
  if (idx === 2 && !chartsInited) { initBenchCharts(); chartsInited = true; }
}
function setQuery(q) { document.getElementById('query-input').value = q; runAgent(); }

async function runAgent() {
  const q = document.getElementById('query-input').value;
  document.getElementById('btn-agent').innerText = "⏳ Agent 运行中...";
  for (let i=0;i<4;i++) {
    const el = document.getElementById('st-'+i);
    el.classList.remove('done');
    el.querySelector('.step-desc').innerText = "执行中...";
  }
  const resp = await fetch('/api/agent', { method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({query: q}) });
  const data = await resp.json();
  document.getElementById('btn-agent').innerText = "🚀 运行 LangGraph Agent";
  document.getElementById('latency-tag').innerText = `端到端 ${data.total_ms} ms`;

  data.trajectory.forEach((line, i) => {
    if (i < 4) {
      const el = document.getElementById('st-'+i);
      el.classList.add('done');
      el.querySelector('.step-desc').innerText = line.replace(/^\[.*?\]\s*/, '');
    }
  });

  const tbody = document.getElementById('triple-tbody');
  tbody.innerHTML = data.triples.map(t => `
    <tr>
      <td style="font-weight:600;color:#e2e8f0;">${t.head}</td>
      <td><span class="badge" style="background:${REL_COLORS[t.relation]||'#475569'}">${t.relation}</span></td>
      <td style="font-weight:600;color:#6ee7b7;">${t.tail}</td>
    </tr>`).join('');

  document.getElementById('docs-box').innerHTML = data.docs.map((d, i) => `<div class="doc-item"><b>[Doc ${i+1}]</b> ${d}</div>`).join('');

  // Render interactive force-directed KG
  const nodeMap = new Map();
  const links = [];
  data.triples.forEach(t => {
    if (!nodeMap.has(t.head)) nodeMap.set(t.head, { name: t.head, symbolSize: 44, itemStyle: { color: '#38bdf8' } });
    if (!nodeMap.has(t.tail)) nodeMap.set(t.tail, { name: t.tail, symbolSize: 40, itemStyle: { color: '#34d399' } });
    links.push({
      source: t.head, target: t.tail,
      label: { show: true, formatter: t.relation, color: '#f8fafc', backgroundColor: REL_COLORS[t.relation]||'#475569', padding: [3,6], borderRadius: 6, fontSize: 11 },
      lineStyle: { color: REL_COLORS[t.relation]||'#94a3b8', width: 2.5, curveness: 0.12 }
    });
  });
  kgChart.setOption({
    tooltip: {},
    series: [{
      type: 'graph', layout: 'force', roam: true, draggable: true,
      edgeSymbol: ['circle', 'arrow'], edgeSymbolSize: [4, 10],
      force: { repulsion: 420, edgeLength: [130, 200] },
      label: { show: true, position: 'bottom', color: '#f1f5f9', fontSize: 12 },
      data: Array.from(nodeMap.values()), links: links
    }]
  });
}

async function runExtract() {
  const s = document.getElementById('sent-input').value;
  document.getElementById('ext-status').innerText = "⏳ 推理中...";
  const resp = await fetch('/api/extract', { method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({sentence: s}) });
  const data = await resp.json();
  document.getElementById('ext-status').innerText = data.ok
    ? `✅ 校验通过 | 耗时 ${data.ms} ms | JSON 合法 + 实体零幻觉`
    : `⚠️ 校验异常 | 耗时 ${data.ms} ms`;
  document.getElementById('ext-json').innerText = data.result ? JSON.stringify(data.result, null, 2) : data.raw;
}

function initBenchCharts() {
  echarts.init(document.getElementById('chart-acc')).setOption({
    tooltip: { trigger: 'axis' },
    legend: { textStyle: { color: '#cbd5e1' } },
    xAxis: { type: 'category', data: ['Base 7B', 'LoRA r=8(q/v)', 'LoRA r=16(all)', 'Merged+FP8'], axisLabel: { color: '#cbd5e1' } },
    yAxis: { type: 'value', max: 100, axisLabel: { color: '#94a3b8' }, splitLine: { lineStyle: { color: '#1e293b' } } },
    series: [
      { name: 'Macro-F1', type: 'bar', data: [36.70, 77.46, 82.53, 82.97], itemStyle: { color: '#38bdf8', borderRadius: [6,6,0,0] } },
      { name: 'Strict E2E', type: 'bar', data: [46.61, 86.14, 89.22, 89.63], itemStyle: { color: '#34d399', borderRadius: [6,6,0,0] } },
      { name: 'Entity Exact', type: 'bar', data: [79.16, 99.79, 99.90, 99.90], itemStyle: { color: '#a78bfa', borderRadius: [6,6,0,0] } }
    ]
  });
  echarts.init(document.getElementById('chart-thr')).setOption({
    tooltip: { trigger: 'axis' },
    legend: { textStyle: { color: '#cbd5e1' } },
    xAxis: { type: 'category', data: ['并发=1', '并发=8', '并发=16', '并发=32'], axisLabel: { color: '#cbd5e1' } },
    yAxis: { type: 'value', axisLabel: { color: '#94a3b8' }, splitLine: { lineStyle: { color: '#1e293b' } } },
    series: [
      { name: 'vLLM FP8 (tok/s)', type: 'line', smooth: true, data: [91.5, 694.4, 1329.6, 2380.8], itemStyle: { color: '#34d399' }, lineStyle: { width: 3 } },
      { name: 'vLLM BF16 (tok/s)', type: 'line', smooth: true, data: [63.0, 476.3, 917.1, 1626.0], itemStyle: { color: '#38bdf8' }, lineStyle: { width: 3 } },
      { name: 'Transformers BF16', type: 'line', data: [36.3, null, null, null], itemStyle: { color: '#f43f5e' }, symbolSize: 10 }
    ]
  });
}

// 默认自动运行一次展示效果
runAgent();
</script>
</body>
</html>"""

@app.get("/", response_class=HTMLResponse)
def index():
    return HTML_PAGE

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=6006)
