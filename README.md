---
domain:
- nlp
tags:
- chatbot
- document-analysis
- productivity-tool
license: MIT License
---

# SciGraph v4.0 · 科研文献混合检索、GRPO 多任务后训练与云边协同智能体工作台

[![Online Demo](https://img.shields.io/badge/ModelScope-Studio%20%E5%9C%A8%E7%BA%BF%E4%BD%93%E9%AA%8C-624AFF?style=flat-square)](https://www.modelscope.cn/studios/ranranzi/llm-sci-assistant)
[![Python](https://img.shields.io/badge/Python-3.9%2B-1E40AF?style=flat-square)](https://www.python.org/)
[![Base Model](https://img.shields.io/badge/Post--Training-Qwen2.5--7B%20(SFT%20%2F%20DPO%20%2F%20GRPO)-047857?style=flat-square)](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)
[![Cloud Serving](https://img.shields.io/badge/Cloud-vLLM%20FP8%20(2380.8%20tok%2Fs)-6D28D9?style=flat-square)](https://github.com/vllm-project/vllm)
[![Edge Deployment](https://img.shields.io/badge/Edge-16GB%20Jetson%20Orin%20NX%20(Zero--API)-0E7490?style=flat-square)](./jetson/README_JETSON.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-B45309?style=flat-square)](./LICENSE)

面向真实科研阅读、跨文献对比、防幻觉问答、综述/开题写作与概念图谱抽取的一站式工作台，同时沉淀了 **「四阶跨语言混合 RAG → Qwen2.5-7B 四合一防遗忘 SFT / 分块省显存 DPO / 在线可验证奖励 GRPO (RLVR) → RTX 4090 vLLM FP8 高并发 → 16GB Jetson Orin NX 零外部 API 离线一体机」** 完整可核验代码与实测报告。

---

## 核心技术闭环与云边协同架构

```text
┌────────────────────────────────────────────────────────────────────────────────────┐
│  上层全栈科研工作台（Swiss Slate & Oxford 学术风 · 零外部 CDN · 原生 SVG 图谱 + SSE 流式） │
│  PDF/TXT 章节解析 · arXiv 实时检索 · 12 字段速读卡 · 横向对比表 · 引用问答 · 综述/开题/PPT │
└───────────────────┬────────────────────────────────────────────┬───────────────────┘
                    │ 四阶跨语言混合 RAG (9.73 ms)                  │ 原生 Function Calling + 句级数值引用核验
┌───────────────────▼───────────────────────────┐  ┌─────────────▼───────────────────┐
│ Okapi BM25 + 稠密语义 (BGE-M3 / Subword-LSA)  │  │ 7 大科研工具注册表 (TOOL_REGISTRY) │
│   → 语种感知通道归一化 RRF → Stage-3 Reranker  │  │ + 小数保护句级数值溯源 & 前提拒答护栏 │
└───────────────────────────────────────────────┘  └─────────────┬───────────────────┘
                                                                 │ OpenAI 兼容接口（离线 / 在线 / 本地一键切换）
┌────────────────────────────────────────────────────────────────▼───────────────────┐
│  自训垂直专家主模型：SciGraph-Qwen2.5-7B-GRPO（无标注图谱 + 7工具规划 + RAFT问答 + 写作回放） │
│  • 云端高并发：RTX 4090 24GB · vLLM FP8 (2,380.8 tok/s, 权重显存 -43.0%, Prefix Cache) │
│  • 边缘一体机：16GB Jetson Orin NX (SM 8.7) · llama-server GGUF Q4_K_M + INT8 KV Cache │
└────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 核心实测成果（全链路 SHA-256 逐题可复算核验）

> 全部离线生成文本、工具调用记录、基座分片指纹与阶段训练凭证均封装于 [`results/scigraph-stage4-results.zip`](results/scigraph-stage4-results.zip)（SHA-256: `fc83fb185876b407ae1c950638005ee2a6c28df4000008411610d82d24e49bb0`），无需 GPU 即可通过 `python scripts/verify_stage4_results.py verify results/scigraph-stage4-results.zip` 一键复算核验（完整对照见 [`docs/STAGE4_RESULTS.md`](docs/STAGE4_RESULTS.md)）。

### 1. v4.0 四合一防遗忘多任务后训练对照（留出测试集 `n = 2,436`，统一贪心解码）

> **训练设计**：SFT（`train=2,480 / val=740`，29.24 min，`loss=0.0674`）→ 离线合并后同起跑线分支对比 **Reference-First 32-Token 分块省显存 DPO**（`1,224` 偏好对，21.13 min，单卡显存峰值封顶 **`18.46 GiB`**）与 **Unsloth 在线采样 GRPO（RLVR）**（`G=4`，`1,224` 步，以三元组集合 F1 + 原文锚定率 + 原生工具 JSON Schema 精确匹配作为确定性可验证奖励）。

| 评测维度 | 题数 | Base 基座 | 四合一 SFT | 分块 DPO | **在线 GRPO（上线主力）** | 关键实验结论 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **无标注单句多三元组 · Strict Micro-F1** | 551 | 1.39% | 32.52% | 29.59% | **32.63%** | 去掉 `[[head]]/<<tail>>` 端到端联合抽取 |
| **无标注单句多三元组 · Relaxed F1（边界容忍）** | 551 | 17.27% | 43.33% | 40.19% | **43.47%** | **超越 EMNLP 2018 专用模型 `SciIE (39.3%)`** |
| **无标注篇章级三元组 · Strict / Relaxed F1** | 188 | 1.43% / 16.42% | **28.76% / 40.38%** | 25.16% / 36.16% | 27.27% / 38.47% | 原文实体零幻觉锚定率 `55.85% → 96.80%~97.21%` |
| **7 大工具调用 · 按工具等权名称 F1** | 230 | 71.43% | **100.00%** | 64.21% | **100.00%** | 离线合成负例致 DPO 低频工具退化，GRPO 零退化 |
| **7 大工具调用 · 参数完全匹配率** | 230 | 56.96% | **93.91%** | 90.00% | **93.91%** | 严格匹配 JSON Schema 键名与论文编号数组 |
| **RAFT 抗干扰引用问答 · 答案+引用双命中** | 297 | 36.70% | 61.28% | **69.02%** | 60.27% | 混入同领域干扰片段下的精确 `[k]` 引用归因 |
| **无证据前提拒答 / 错引纠偏通过率** | 50 / 50 | 6.00% / 0.00% | **98.00% / 98.00%** | 96.00% / **98.00%** | **98.00% / 98.00%** | 拦截超纲提问并主动纠正跨论文指标张冠李戴 |
| **12 字段速读卡 / 中英综述词元 F1（防遗忘）** | 3 / 90 | 0.00% / 23.92% | **88.89%** / 99.41% | 86.11% / **99.85%** | **88.89%** / 99.36% | 速读卡 Schema 100% 合格，中文综述 F1 100% |

### 2. 四阶跨语言混合 RAG 消融实验（64 双语科研查询 × 288 学术章节片段）

| 检索阶段（`scripts/eval_rag_ablation.py`） | Recall@1 | Recall@3 | Recall@5 | MRR@5 | 章节消歧 R@1 | 平均延迟 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 阶段 1 · 纯词频检索（`Okapi BM25`） | 65.62% | 71.88% | 73.44% | 68.88% | 81.25% | 1.05 ms |
| 阶段 2 · 稠密语义检索（`Dense Semantic`） | 75.00% | 84.38% | **95.31%** | 81.85% | 81.25% | 8.32 ms |
| 阶段 3 · 语种感知双路融合（`Script-Aware RRF`） | 76.56% | **90.62%** | 93.75% | 83.78% | 93.75% | 8.82 ms |
| **阶段 4 · 混合融合 + 交叉精排（`RRF + Reranker`）** | **78.12% (+12.50pp)** | **90.62%** | 93.75% | **83.98% (+15.10pp)** | **100.00%** | **9.73 ms** |

### 3. `SciGraph-AgentBench` 端到端多轮科研 Agent 评测（32 任务 / 40 轮真机工具调用）

| 模型 | 工具协议 | 32 题总通过率 | 工具 F1 | **跨工具多跳 (`multi_hop`)** | 多轮指代消解 | **8 题陷阱拒答率** | 句级数值溯源 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `DeepSeek-V4-Flash`（云端 Teacher API） | 40/40 Native FC | **78.12%** | 80.24% | 62.50% | **100.0%** | **100.0% (8/8)** | 97.51% |
| `Qwen2.5-7B-Base`（原版基座） | 40/40 Native FC | **78.12%** | **93.75%** | 62.50% | **100.0%** | **100.0% (8/8)** | **100.0%** |
| `SciGraph-7B-SFT`（四合一微调） | 40/40 Native FC | 62.50% | 81.25% | 62.50% | **100.0%** | **100.0% (8/8)** | **100.0%** |
| `SciGraph-7B-DPO`（分块 DPO） | 40/40 Native FC | 62.50% | 77.60% | 50.00% | 92.59% | **100.0% (8/8)** | **100.0%** |
| **`SciGraph-7B-GRPO`（在线 RLVR 主力）** | **40/40 Native FC** | 62.50% | 78.23% | **75.00%（全场第一）** | **100.0%** | **100.0% (8/8)** | 96.88% |

### 4. 云端高并发量化压测（RTX 4090 24GB）与边缘 16GB Jetson Orin NX 部署

- **第一阶段标记关系消融 & vLLM FP8 吞吐（SciERC `n = 974`）**：LoRA `r=16 (all)` 将 7 类关系 `Macro-F1` 从基座 `36.70%` 提升至 `82.97%`（实体精确匹配 `99.90%`，严格端到端 `89.63%`）；离线合并消除 `1.97×` PEFT 旁路延迟，开启 RTX 4090 原生 **FP8 量化**后权重显存 `14.33 GiB → 8.17 GiB`（**-43.0%**），32 并发总吞吐达 **`2,380.8 tok/s`**（相对 Transformers BF16 提速 **`65.59×`**，`P99 = 1.73 s < 2.0 s SLA`）；`scripts/bench_vllm.py` 新增 `diverse_scierc`（64 篇异构真实摘要）与 `multi_turn_agent`（多轮长前缀 Prefix Caching 对比）双负载模式。
- **16GB NVIDIA Jetson Orin NX 全离线一体机（[`jetson/README_JETSON.md`](jetson/README_JETSON.md)）**：针对 Ampere `SM 8.7` 编译 CUDA 版 `llama-server`，挂载 `scigraph-qwen2.5-7b-grpo-q4_k_m.gguf (~4.4 GiB)`，开启 `--jinja` 原生工具模板、`--cache-reuse 256` 多轮前缀 KV 复用与 `-ctk/-ctv q8_0` 8-bit KV Cache，配合本地 `BM25 + BGE-M3 + Reranker` 仅占 **`~7.5 GiB / 16 GiB`** 统一内存即可 **100% 脱离外部 API** 驱动全部 5 大科研模块，并提供 `jetson/bench_jetson_tegrastats.py` 采样整板功耗与 `tok/s/W` 能效比。

---

## 快速启动（支持挂载自训 7B 本地模型 / Jetson 边缘盒 / 在线 API / 零配置离线）

### 方式一：Windows 本地一键挂载自训 `SciGraph-Qwen2.5-7B-GRPO` 模型
将导出的 `scigraph-qwen2.5-7b-grpo-q4_k_m.gguf` 放到 `E:\`（或传入自定义路径），若本机装有 `llama-server` 或 `Ollama`，直接双击 **`start_local_7b.bat`**（或仅运行 `python scripts/web_server.py` 后点击网页右上角运行模式胶囊 → 切换到 **「本地」** → 一键选择 **「自训 7B · 本机 / Jetson GGUF」** 或 **「Ollama 本地」**）：

```bash
pip install -r requirements.txt
# 1) 直接挂载自训 GGUF 本地大模型启动（Windows）：
start_local_7b.bat E:\scigraph-qwen2.5-7b-grpo-q4_k_m.gguf
# 2) 或常规启动 Web 工作台（支持随时在网页右上角切换 离线 / 在线 API / 本地 7B）：
python scripts/web_server.py
```

### 方式二：16GB NVIDIA Jetson Orin NX 一键全离线工作站

```bash
GGUF_PATH=~/models/scigraph-qwen2.5-7b-grpo-q4_k_m.gguf bash jetson/start_jetson_orin.sh
# 边缘端 tegrastats 统一内存、首字延迟与每瓦特能效比 (tok/s/W) 实测：
python3 jetson/bench_jetson_tegrastats.py --out_file results/jetson_orin_nx_q4_metrics.json
```

### 方式三：一键复现评测与密码学核验

```bash
# 1. 复现四阶混合 RAG 检索消融（64 查询 × 288 学术片段）
python scripts/eval_rag_ablation.py

# 2. 无需 GPU 一键逐题复算核验 Stage 4 四组模型 (2,436×4 离线 + 32×4 AgentBench) 并导出报告
python scripts/verify_stage4_results.py verify results/scigraph-stage4-results.zip
python scripts/summarize_stage4_run.py results/scigraph-stage4-results.zip --out docs/STAGE4_RESULTS.md

# 3. 运行单元测试套件
python -m unittest discover -s tests
```

---

## 目录结构

```text
llm-sci-assistant/
├── configs/                  # Stage-4 多任务 SFT/Merge/DPO、SciERC LoRA 消融与 BGE 权重指纹配置
├── data/                     # 预置科研论文包、64 题 RAG 消融集、32 题 AgentBench、Stage-4 留出评测集
├── docs/                     # STAGE4 训练指南、STAGE4_RESULTS 四组核验报告、BGE 消融说明与预览截图
├── jetson/                   # 16GB Jetson Orin NX 一键 GGUF 导出、SM 8.7 启动器、Ollama Modelfile 与 tegrastats 压测
├── results/                  # 已核验的 Stage-4 结果归档 (.zip)、DeepSeek Teacher 基线与 RAG 消融 JSON
├── scripts/
│   ├── web_server.py         # FastAPI / 标准库双栈 Web 服务（含 SSE 流式与本地自训模型自动发现）
│   ├── hybrid_retriever.py   # 四阶跨语言混合检索引擎（BM25 + Dense + Script-Aware RRF + Reranker）
│   ├── research_agent.py     # 7 工具原生 Function Calling 科研 Agent + 句级数值引用忠实度核验
│   ├── paper_engine.py       # PDF 学术章节切分、12 字段速读卡、横向对比、综述/开题/PPT 生成
│   ├── sci_agent.py          # 无标注单句/篇章多三元组图谱抽取 + LangGraph 3 道防幻觉自检状态机
│   ├── train_grpo_7b.py      # Unsloth / TRL 在线采样可验证奖励 GRPO (RLVR) 训练器
│   ├── resume_stage4.py      # Reference-First 32-Token 分块省显存 DPO (18.46 GiB) 与断点续跑器
│   ├── verify_stage4_results.py # 官方基座分片、训练谱系与 9,744 条离线预测 + AgentBench 密码学核验器
│   ├── bench_vllm.py         # vLLM 异构真实摘要 & 多轮 Agent Prefix Caching 异步流式压测
│   └── benchmarks_v4.py      # Web 技术实测看板数据源（无损包装 benchmarks.py 保持核验指纹）
├── static/                   # 零外部依赖学术风前端（index.html + styles.css + app.js）
├── tests/                    # 防奖励作弊、防未来信息泄露与检索计分回归测试
├── start.bat                 # Windows 零配置启动脚本
└── start_local_7b.bat        # Windows 一键挂载自训 SciGraph-7B-GRPO 本地模型启动脚本
```

## 开源协议

本项目基于 [MIT License](./LICENSE) 开源。
