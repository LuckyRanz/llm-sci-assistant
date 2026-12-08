import json
import time
import html
import requests
import gradio as gr
import sys
sys.path.append("/root/autodl-tmp/llm-sci-assistant/scripts")
from sci_agent import agent, VLLM_URL, MODEL_NAME, VALID_RELS

REL_COLORS = {
    "USED-FOR": "#2563eb",
    "COMPARE": "#dc2626",
    "PART-OF": "#7c3aed",
    "HYPONYM-OF": "#059669",
    "FEATURE-OF": "#d97706",
    "CONJUNCTION": "#0891b2",
    "EVALUATE-FOR": "#db2777",
}

def render_kg_svg(triples):
    if not triples:
        return "<div style='padding:20px;color:#64748b;'>暂无可展示的科研知识三元组</div>"
    row_h = 84
    svg_h = max(120, len(triples) * row_h + 24)
    svg_w = 820
    lines = [
        f'<svg width="100%" viewBox="0 0 {svg_w} {svg_h}" xmlns="http://www.w3.org/2000/svg" '
        f'style="background:#f8fafc;border:1px solid #e2e8f0;border-radius:10px;font-family:sans-serif;">',
        '<defs><marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        '<path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/></marker></defs>'
    ]
    for i, t in enumerate(triples):
        y = 48 + i * row_h
        h_txt = html.escape(t["head"][:32] + ("..." if len(t["head"]) > 32 else ""))
        t_txt = html.escape(t["tail"][:32] + ("..." if len(t["tail"]) > 32 else ""))
        rel = t["relation"]
        color = REL_COLORS.get(rel, "#334155")
        # Head node
        lines.append(f'<rect x="20" y="{y-22}" width="250" height="44" rx="8" fill="#eff6ff" stroke="#3b82f6" stroke-width="1.5"/>')
        lines.append(f'<text x="145" y="{y+5}" text-anchor="middle" font-size="13" font-weight="600" fill="#1e3a8a">{h_txt}</text>')
        # Arrow + Relation badge
        lines.append(f'<line x1="270" y1="{y}" x2="542" y2="{y}" stroke="{color}" stroke-width="2" marker-end="url(#arrow)"/>')
        lines.append(f'<rect x="345" y="{y-14}" width="130" height="26" rx="13" fill="{color}"/>')
        lines.append(f'<text x="410" y="{y+4}" text-anchor="middle" font-size="11" font-weight="700" fill="#ffffff">{rel}</text>')
        # Tail node
        lines.append(f'<rect x="550" y="{y-22}" width="250" height="44" rx="8" fill="#f0fdf4" stroke="#10b981" stroke-width="1.5"/>')
        lines.append(f'<text x="675" y="{y+5}" text-anchor="middle" font-size="13" font-weight="600" fill="#065f46">{t_txt}</text>')
    lines.append("</svg>")
    return "\n".join(lines)

def run_agent_ui(query):
    if not query.strip():
        return "请输入科研检索关键词", [], ""
    res = agent.invoke({
        "query": query.strip(), "retrieved_docs": [], "raw_extractions": [],
        "verified_triples": [], "errors": [], "retry_count": 0, "trajectory": []
    })
    traj_md = "\n".join([f"- {s}" for s in res["trajectory"]])
    rows = [[t["head"], t["relation"], t["tail"]] for t in res["verified_triples"]]
    svg_html = render_kg_svg(res["verified_triples"])
    return traj_md, rows, svg_html

def run_single_extract(sentence):
    if not sentence.strip():
        return "{}", "请输入带 [[头实体]] 和 <<尾实体>> 标记的英文论文句子"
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
    resp = requests.post(
        VLLM_URL,
        json={
            "model": MODEL_NAME,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": f"Sentence: {sentence.strip()}"},
            ],
            "max_tokens": 96,
            "temperature": 0.0,
        },
        timeout=60,
    ).json()
    ms = (time.perf_counter() - t0) * 1000
    raw = resp["choices"][0]["message"]["content"].strip()
    try:
        obj = json.loads(raw)
        ok_rel = str(obj.get("relation", "")).upper() in VALID_RELS
        ok_ent = obj.get("head", "") in sentence and obj.get("tail", "") in sentence
        status = f"✅ 校验通过 | 耗时 {ms:.1f} ms | JSON合法 + 实体零幻觉" if (ok_rel and ok_ent) else f"⚠️ 检测到异常 | 耗时 {ms:.1f} ms"
        pretty = json.dumps(obj, ensure_ascii=False, indent=2)
    except Exception as e:
        status = f"❌ JSON 解析失败 ({e}) | 耗时 {ms:.1f} ms"
        pretty = raw
    return pretty, status

BENCH_MD = """
### 1. LoRA 微调与消融实验（ACL SciERC 全量 974 条严格隔离测试集）
| 模型版本 | Strict JSON | 实体零幻觉率 | 关系 Acc | **关系 Macro-F1** | **端到端 E2E** | 974条耗时 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Base (`Qwen2.5-7B-Instruct`) | 99.59% | 79.16% | 56.37% | 36.70% | 46.61% | 88.0s |
| LoRA SFT (`r=8, q/v`) | 100.00% | 99.79% | 86.24% | 77.46% | 86.14% | 123.0s |
| LoRA SFT (`r=16, all`) | 100.00% | 99.90% | 89.32% | 82.53% | 89.22% | 173.4s |
| **Merged + vLLM FP8 量化** | **100.00%** | **99.90%** | **89.73%** | **82.97%** | **89.63%** | **13.8s** |

### 2. 推理引擎与 FP8 量化高并发压测（RTX 4090，512 in / 128 out，贪心解码）
| 推理方案 | 并发数 | 总吞吐 (tok/s) | TTFT (ms) | TPOT (ms) | 请求 P99 (s) | 权重显存 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Transformers BF16 | 1 | 36.3 | 59.0 | 27.3 | 3.89 | 14.33 GiB |
| vLLM BF16 | 1 / 8 / 16 / 32 | 63.0 / 476.3 / 917.1 / 1626.0 | 46.2 ~ 187.4 | 15.6 ~ 18.3 | 2.03 ~ 2.55 | ~14.3 GiB |
| **vLLM FP8** | **1 / 8 / 16 / 32** | **91.5 / 694.4 / 1329.6 / 2380.8** | **44.8 ~ 182.1** | **10.7 ~ 12.0** | **1.40 ~ 1.73** | **8.17 GiB (-43%)** |
"""

with gr.Blocks(title="Sci-LLM-Assistant 科研文献智能分析平台", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🔬 Sci-LLM-Assistant：科研文献结构化抽取与知识图谱 Agent")
    gr.Markdown("底座：**Qwen2.5-7B-SciERC (LoRA r=16 Merged)** ｜ 推理引擎：**vLLM FP8 硬件量化** ｜ 编排框架：**LangGraph**")

    with gr.Tab("🔍 科研 Agent 检索与图谱"):
        with gr.Row():
            q_in = gr.Textbox(label="输入科研主题 / 关键词（英文）", value="visual tracking object structure particle filter", scale=4)
            btn_run = gr.Button("🚀 运行科研 Agent", variant="primary", scale=1)
        gr.Examples(
            examples=[
                ["visual tracking object structure particle filter"],
                ["neural network machine translation accuracy evaluation"],
                ["speech recognition acoustic model language"],
            ],
            inputs=q_in,
        )
        kg_out = gr.HTML(label="科研知识图谱可视化")
        with gr.Row():
            traj_out = gr.Markdown(label="LangGraph 执行轨迹")
            tbl_out = gr.Dataframe(headers=["Head 实体", "学术关系", "Tail 实体"], label="自检通过的科研三元组")
        btn_run.click(run_agent_ui, inputs=q_in, outputs=[traj_out, tbl_out, kg_out])

    with gr.Tab("✍️ 论文句子实时抽取"):
        s_in = gr.Textbox(
            label="输入带 [[头实体]] 和 <<尾实体>> 标记的科研句子",
            value="In this paper, we propose [[ MWC-Net ]] to improve << hyperspectral image compression >> performance.",
            lines=3,
        )
        btn_ext = gr.Button("⚡ 调用 vLLM FP8 专家模型抽取", variant="primary")
        with gr.Row():
            json_out = gr.Code(label="严格 JSON 输出", language="json")
            stat_out = gr.Textbox(label="防幻觉校验与耗时")
        btn_ext.click(run_single_extract, inputs=s_in, outputs=[json_out, stat_out])

    with gr.Tab("📊 模型微调与 FP8 压测看板"):
        gr.Markdown(BENCH_MD)

demo.launch(server_name="0.0.0.0", server_port=6006)
