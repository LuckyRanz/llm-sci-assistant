---
domain:
- nlp
tags:
- chatbot
- document-analysis
- productivity-tool
license: MIT License
---

# SciGraph v3.0 · 科研论文阅读、综述写作与开题创新助手

[![Online Demo](https://img.shields.io/badge/ModelScope-Studio%20%E5%9C%A8%E7%BA%BF%E4%BD%93%E9%AA%8C-624AFF?style=flat-square)](https://www.modelscope.cn/studios/ranranzi/llm-sci-assistant)
[![Python](https://img.shields.io/badge/Python-3.9%2B-1E40AF?style=flat-square)](https://www.python.org/)
[![Base Model](https://img.shields.io/badge/Model-Qwen2.5--7B--Instruct-047857?style=flat-square)](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)
[![Serving](https://img.shields.io/badge/Serving-vLLM%20FP8%20(2380.8%20tok%2Fs)-6D28D9?style=flat-square)](https://github.com/vllm-project/vllm)
[![Workflow](https://img.shields.io/badge/Agent-LangGraph%203--Gate%20Guardrails-0E7490?style=flat-square)](https://github.com/langchain-ai/langgraph)
[![License: MIT](https://img.shields.io/badge/License-MIT-B45309?style=flat-square)](./LICENSE)

面向真实科研全流程的一站式工作台，同时包含 **RTX 4090 单卡端到端大模型后训练、推理量化与高并发压测的完整可复现代码**（**大小模型协同架构 · 浅色学术风 · 零外部 CDN 依赖 · 支持 0 显卡开箱运行**）。

- **上层科研工作台（面向真实读论文/写综述/开题）**：支持本地 PDF/TXT 上传、免费在线检索 arXiv 真论文、结构化速读卡、**Elicit** 风格横向对比矩阵（Markdown/CSV 导出）、**PaperQA2** 风格带 `[1]` 引用防编造问答、中/英 **Related Work** 综述草稿 + 一键打包 `.bib` BibTeX、**技术演进与开题创新点挖掘**。
- **底层垂直专家闭环（面向算法 / Infra / Agent 工程实践）**：基于 **ACL SciERC**（`Train 3,219 / Val 455 / Test 974`，严格去重防泄露）对 **Qwen2.5-7B-Instruct** 完成 `LoRA SFT 消融 → DPO 负向对比归因 → 离线权重合并 → vLLM FP8 硬件量化 → 并发压测 → LangGraph 4 节点防幻觉自检状态机` 全链路落地。

---

## 界面预览

| 1. 论文库与结构化速读（默认首页） | 2. Related Work 综述写作 & `.bib` 一键打包 |
| :---: | :---: |
| ![论文库与速读](docs/preview_library.png) | ![综述与BibTeX](docs/preview_review_bibtex.png) |

| 3. RTX 4090 真实消融精度与并发压测看板 |
| :---: |
| ![实测压测看板](docs/preview_benchmarks.png) |

> **通俗友好设计**：默认采用中文大白话说明 + 悬浮 `?` 术语提示 + 30 秒看懂术语小词典 + 关系图谱默认中文边标签（一键 `中文 / EN` 切换），非 AI 专业读者也能直接上手；同时保留 `一图看懂 / 算法 / Infra / Agent` 四视角切换满足技术评审。

---

## 大小模型协同架构

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│  上层应用与综合推理层（OpenAI 兼容云端 API：通义千问 / DeepSeek / 本地离线回退）    │
│  PDF/TXT 解析 · arXiv 实时检索 · 结构化速读卡 · 对比矩阵 · RAG 问答 · 综述 · 创新点 │
└──────────────────────────────────────┬───────────────────────────────────────┘
                                       │ OpenAI 兼容协议 + 引用编号自动核验
┌──────────────────────────────────────▼───────────────────────────────────────┐
│  底层垂直专家工具层（单卡 RTX 4090 · Qwen2.5-7B LoRA SFT + vLLM FP8）          │
│  LangGraph: BM25 召回 (~2ms) → 专家抽取 → 3 道防幻觉自检 ↺ 选择性重试 → SVG 图谱 │
└──────────────────────────────────────────────────────────────────────────────┘
```

### 5 大核心页面

1. **论文库与速读**：拖拽上传 `.pdf / .txt / .md`（支持 `pypdf` 及内置纯 Python `FlateDecode` 回退）、实时搜索 arXiv（中文关键词自动双语扩展）、粘贴摘要导入，内置 **3 套预置真实论文包**；右侧支持 **「结构化速读卡 / 章节与原文定位」** 双视图，自动切分 PDF/全文学术章节（摘要 / 背景 / 相关工作 / 方法 / 实验 / 局限 / 结论），支持双语关键词高亮与一键带入多轮对话追问。
2. **对比与问答（含多轮工具调用 Agent）**：Elicit 风格多篇论文横向对比表（导出 Markdown / Excel 兼容 CSV）+ **参考 ModelScope-Agent `BaseTool` / `TOOL_REGISTRY` 范式的多轮科研 Agent 对话**（挂载 **7 个可开关真实工具**：论文库总览、章节原文检索、多篇横向对比、联网搜 arXiv、专家关系抽取、创新点挖掘、综述/开题/PPT 生成；带会话记忆、可折叠 ReAct 执行轨迹、对话内 arXiv 一键入库与 `[1]..[N]` 引用核验），并保留 PaperQA2 风格单轮原文速查模式。
3. **综述与创新点**：
   - **开题与创新点挖掘（Gap & Idea Finder）**：技术演进时间线 → 共性研究空白（附 `[1]` 依据）→ 可执行创新点提案（含三维评分、科学假设、技术路线、推荐基线与消融清单），支持全屏预览并一键导出 **完整开题报告初稿（`.md`）** 与 **组会精读 / 开题答辩 PPT 大纲（`.md`，兼容 Marp / Slidev / Kimi / WPS AI 一键排版）**。
   - **Related Work 综述写作**：支持中文 / SCI 英文 × 按技术路线 / 时间演进 / 对比批判 3 种组织风格，自动打包全部论文 `references.bib`。
4. **关系图谱**：支持 **当前论文库跨篇概念图谱**、**ACL SciERC LangGraph 自检 Agent 演示**（含「模拟 AI 写错后自动改错」前后 Diff 与多跳关联链高亮）、**单句划词提取测试**；纯 SVG 力导向/分层双布局，无重叠两行换行与矢量 `SVG / JSON` 导出。
5. **技术与实测**：通俗术语小词典、4 视角亮点切换、全套交互式 SVG 实测图表（含 **2.0s SLA 红线** 与 24 GiB 显存分布条）以及 **5 条真实工程踩坑与消融归因心得**。

---

## 核心实测指标（单卡 RTX 4090 24 GiB）

> 数据集：`ACL SciERC`（`hrithikpiyush/scierc`，7 类科研关系：`USED-FOR / COMPARE / PART-OF / HYPONYM-OF / FEATURE-OF / CONJUNCTION / EVALUATE-FOR`），严格去重隔离划分 `Train 3,219 / Val 455 / Test 974`，统一贪心解码（`temperature=0` / `do_sample=False`）。

### 1. 端到端精度与消融实验（Test `n = 974`）

| 模型版本 | 推理引擎 | Strict JSON | Entity Exact | Relation Acc | Macro-F1 | Strict E2E | 974 句耗时 | 结论说明 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Base 7B（未微调） | Transformers BF16 | 99.59% | 79.16% | 56.37% | 36.70% | 46.61% | 88.0 s | 裸考基线：~1/5 样本改写实体 |
| LoRA `r=8 (q/v)`（未合并） | PEFT BF16 | 100.00% | 99.79% | 86.24% | 77.46% | 86.14% | 123.0 s | 仅注意力层，Macro-F1 +40.76pp |
| LoRA `r=16 (all)`（未合并） | PEFT BF16 | 100.00% | 99.90% | 89.32% | 82.53% | 89.22% | 173.4 s | 全线性层再 +5.07pp；未合并慢 1.97× |
| SFT + DPO `r=8 (all)`（未合并） | PEFT BF16 | 100.00% | 99.90% | 87.68% | 81.82% | 87.58% | 153.0 s | 负向消融（见下方归因分析） |
| **Merged + vLLM FP8（上线）** | **vLLM FP8 (c=32)** | **100.00%** | **99.90%** | **89.73%** | **82.97%** | **89.63%** | **13.8 s** | **精度零掉点，较未合并快 12.6×** |

<details>
<summary><strong>为什么没有上线 DPO？负向消融实验归因分析（点击展开）</strong></summary>

- **构造方式（零测试集泄露）**：仅使用 `scierc_train + scierc_val`（严格隔离 `scierc_test`），用 vLLM 对训练集做 On-Policy 在线难例挖掘收集真实错题作为 `rejected`，并针对非 `USED-FOR` 少数类补充 600 条易混淆关系负样本（见 `scripts/build_dpo_data.py`），使用 `lr=5e-6`、`pref_beta=0.1`、`sigmoid` loss 训练 2 个 epoch（见 `configs/qwen25_7b_dpo.yaml`）。
- **实测现象**：974 条隔离测试集上 `Relation Acc` 由 `89.32%` 回落至 `87.68%`（`-1.64pp`），`Macro-F1` 由 `82.53%` 回落至 `81.82%`（`-0.71pp`），`Strict E2E` 由 `89.22%` 降至 `87.58%`。
- **根因归因**：
  1. **序列级似然偏移（Likelihood Displacement）**：本任务输出为 ~20 token 的确定性短 JSON，`chosen` 与 `rejected` 前 **~95% token 前缀完全一致**（仅末尾 `relation` 字段不同），标准序列级 DPO 同时压低共享前缀梯度易造成分布偏移；
  2. **先验分布偏移**：600 条少数类过采样负样本改变了高频关系 `USED-FOR` 的决策边界。
- **工程决策**：以数据为准绳，保留 **`SFT (LoRA r=16, all) + 离线权重合并 + vLLM FP8`** 作为最终上线基线。

</details>

### 2. 高并发推理引擎压测（统一 `512 in / 128 out`，贪心解码）

| 推理引擎 | 并发数 | 总吞吐 (tok/s) | TTFT (ms) | TPOT (ms) | P99 延迟 (s) | 相对基线加速 | 2.0s SLA |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Transformers BF16 | 1 | 36.3 | 59.0 | 27.3 | 3.89 | 1.00× | 未达标 |
| vLLM BF16 | 1 | 63.0 | 46.2 | 15.6 | 2.03 | 1.74× | 接近 |
| vLLM BF16 | 8 | 476.3 | 88.0 | 16.2 | 2.16 | 13.12× | 未达标 |
| vLLM BF16 | 16 | 917.1 | 116.8 | 16.6 | 2.24 | 25.26× | 未达标 |
| vLLM BF16 | 32 | 1,626.0 | 187.4 | 18.3 | 2.55 | 44.79× | 未达标 |
| vLLM FP8 | 1 | 91.5 | 44.8 | 10.7 | 1.40 | 2.52× | 达标 |
| vLLM FP8 | 8 | 694.4 | 87.0 | 10.9 | 1.48 | 19.13× | 达标 |
| vLLM FP8 | 16 | 1,329.6 | 115.1 | 11.2 | 1.55 | 36.63× | 达标 |
| **vLLM FP8** | **32** | **2,380.8** | **182.1** | **12.0** | **1.73** | **65.59×** | **达标** |

- **显存优化**：模型权重显存 `14.33 GiB → 8.17 GiB`（**-43.0%**），在 24 GiB 单卡上腾出 **11.84 GiB** FP8 KV Cache 空间（`gpu_memory_utilization=0.90`，总进程显存 `21,122 / 24,564 MiB`）。
- **关键排障**：定位并解决 RTX 4090 + CUDA 12.1 下 vLLM FlashInfer JIT 采样算子编译冲突，通过 `export VLLM_USE_FLASHINFER_SAMPLER=0` + `--attention-backend FLASH_ATTN` 稳定启动。

---

## 快速启动（Web 工作台）

### 方式一：本地 Windows / macOS / Linux（0 显卡 / 0 密钥即可体验）

```bash
# 1. 克隆仓库
git clone https://github.com/LuckyRanz/llm-sci-assistant.git
cd llm-sci-assistant

# 2. 安装轻量 Web 依赖（推荐安装 pypdf 提升复杂 PDF 解析；即使不装也可依赖内置回退直接运行）
pip install -r requirements.txt

# 3. 启动工作台（默认 6006 端口；Windows 也可直接双击 start.bat）
python scripts/web_server.py
```

浏览器打开 **http://127.0.0.1:6006/**：
- **离线即用**：无需 GPU 或 API Key，3 套预置论文包、arXiv 检索、PDF/TXT 导入、对比表、BM25 引用问答、综述模板、创新点挖掘与 974 条 SciERC 检索均可直接体验。
- **接入云端大模型（日常写论文推荐）**：点击右上角引擎状态胶囊 → 选择 **通义千问** 或 **DeepSeek** → 填入 `sk-...` 测试连通即可解锁深度速读、长文问答与 SCI 综述润色（也可复制 `.env.example` 为 `.env` 配置；密钥仅驻留内存，绝不写入代码）。

### 方式二：AutoDL / RTX 4090 一键启动 vLLM FP8 + Web UI

```bash
chmod +x start_autodl.sh
MODEL_PATH=/root/autodl-tmp/models/Qwen2.5-7B-SciERC-Merged ./start_autodl.sh
```

---

## 完整实验复现指南（RTX 4090 + LLaMA-Factory + vLLM）

> 仓库已附带 974 条严格隔离测试集 `data/scierc_test.json`，不包含大体积模型权重（`*.safetensors`）。

```bash
# 安装 GPU 训练与压测依赖（建议在独立 venv 中安装 vllm）
pip install -r requirements-train.txt

# 1. 下载、清洗并严格去重划分 ACL SciERC（Train 3,219 / Val 455 / Test 974）
python scripts/prepare_data.py --hf_mirror https://hf-mirror.com

# 2. 评测未微调 Base 7B 基线
python scripts/eval_model.py \
  --base_model /root/autodl-tmp/models/Qwen2.5-7B-Instruct \
  --out_file results/pred_base.jsonl

# 3. LoRA SFT 消融训练（r=8 仅注意力层 vs r=16 全线性层）
llamafactory-cli train configs/qwen25_7b_lora_r8_qv.yaml
llamafactory-cli train configs/qwen25_7b_lora_r16.yaml

# 4. 评测未合并 LoRA 适配器（同时观测到 1.40× / 1.97× 旁路推理开销）
python scripts/eval_model.py --lora_path saves/qwen25_7b_lora_r8_qv --out_file results/pred_sft_r8.jsonl
python scripts/eval_model.py --lora_path saves/qwen25_7b_lora_r16   --out_file results/pred_sft_r16.jsonl

# 5. 离线合并 LoRA r=16 权重至主模型
llamafactory-cli export configs/merge_r16.yaml

# 6. 原生 Transformers BF16 单路压测（512 in / 128 out）
python scripts/bench_transformers.py --model_path /root/autodl-tmp/models/Qwen2.5-7B-SciERC-Merged

# 7. 启动 vLLM FP8 服务并执行并发压测 + 974 条精度零掉点验证
export VLLM_USE_FLASHINFER_SAMPLER=0
vllm serve /root/autodl-tmp/models/Qwen2.5-7B-SciERC-Merged \
  --port 8000 --quantization fp8 --max-model-len 4096 \
  --gpu-memory-utilization 0.90 --attention-backend FLASH_ATTN

python scripts/bench_vllm.py --tag "vLLM FP8" --port 8000
python scripts/eval_vllm_fp8.py --port 8000 --concurrency 32

# 8.（可选）复现 DPO 负向消融实验（零测试集泄露：仅用 train + val）
python scripts/build_dpo_data.py \
  --model /root/autodl-tmp/models/Qwen2.5-7B-SciERC-Merged \
  --data_dir data
# 停止 vLLM 释放显存后执行：
llamafactory-cli train configs/qwen25_7b_dpo.yaml
python scripts/eval_model.py \
  --base_model /root/autodl-tmp/models/Qwen2.5-7B-SciERC-Merged \
  --lora_path saves/qwen25_7b_dpo \
  --out_file results/pred_sft_dpo.jsonl

# 9.（可选·0 显卡）在 974 条同口径测试集上评测云端 API Zero-Shot 基线（支持断点续跑）
python scripts/eval_api_baseline.py --model qwen-plus --test_file data/scierc_test.json
```

---

## 目录结构

```text
llm-sci-assistant/
├── configs/
│   ├── qwen25_7b_lora_r8_qv.yaml   # 消融配置：仅注意力层 q/v (r=8)
│   ├── qwen25_7b_lora_r16.yaml     # 最优配置：全线性层 (r=16, BF16)
│   ├── qwen25_7b_dpo.yaml          # DPO 负向消融配置 (r=8, lr=5e-6, beta=0.1)
│   └── merge_r16.yaml              # LoRA 离线权重合并配置
├── data/
│   ├── starter_packs.json          # 3 套预置真实论文包（13 篇结构化文献）
│   ├── demo_corpus.json            # 30 条互联 SciERC + 演示语料
│   └── scierc_test.json            # 974 条严格隔离 ACL SciERC 测试集
├── docs/
│   ├── preview_library.png         # 首页：论文库与结构化速读
│   ├── preview_review_bibtex.png   # 综述写作与 BibTeX 打包
│   └── preview_benchmarks.png      # RTX 4090 实测图表看板
├── scripts/
│   ├── web_server.py               # FastAPI 服务（含零依赖 stdlib HTTP 回退）
│   ├── research_agent.py           # ModelScope-Agent 风格工具注册表、多轮记忆与 ReAct 对话循环
│   ├── paper_engine.py             # PDF/TXT 章节解析、arXiv 检索、RAG 问答、开题/PPT 导出引擎
│   ├── sci_agent.py                # LangGraph 4 节点状态机、选择性重试与 3 重防幻觉校验
│   ├── benchmarks.py               # 真实 RTX 4090 实验数据与 7 类关系本体
│   ├── prepare_data.py             # SciERC 下载、清洗、去重与 LLaMA-Factory 注册
│   ├── build_dpo_data.py           # train+val 在线难例挖掘与 DPO 偏好对构造
│   ├── eval_model.py               # Base / LoRA / DPO 统一 5 指标评测脚本
│   ├── eval_vllm_fp8.py            # vLLM FP8 并发精度验证脚本
│   ├── eval_api_baseline.py        # 云端 API Zero-Shot 同口径评测脚本（支持断点续跑）
│   ├── bench_transformers.py       # 原生 Transformers BF16 延迟/吞吐基线压测
│   └── bench_vllm.py               # vLLM 1/8/16/32 路异步流式并发压测
├── static/
│   ├── index.html                  # 5 页浅色学术工作台
│   ├── styles.css                  # Swiss-Academic 暖象牙配色样式（零外部 CDN）
│   └── app.js                      # 纯 SVG 交互图谱、图表渲染与前后端交互逻辑
├── start.bat                       # Windows 一键启动脚本
├── start_autodl.sh                 # AutoDL (vLLM FP8 + Web UI) 一键启动脚本
├── requirements.txt                # 轻量 Web 运行依赖
├── requirements-train.txt          # 可选 GPU 训练与压测依赖说明
├── .env.example                    # 环境变量配置模板
├── .gitignore                      # 自动忽略模型权重、.env、日志与 user_library.json
├── LICENSE                         # MIT 开源协议
└── README.md
```

---

## 致谢与灵感来源

- 模型与框架：[Qwen2.5](https://github.com/QwenLM/Qwen2.5)、[LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory)、[vLLM](https://github.com/vllm-project/vllm)、[LangGraph](https://github.com/langchain-ai/langgraph)
- 数据集：[ACL SciERC (`hrithikpiyush/scierc`)](https://huggingface.co/datasets/hrithikpiyush/scierc)
- 科研 Agent 产品设计参考：[ModelScope-Agent](https://github.com/modelscope/modelscope-agent)、[Ai2 ScholarQA](https://github.com/allenai/ai2-scholarqa-lib)、[PaperQA2](https://github.com/Future-House/paper-qa)、[Elicit](https://elicit.com/)、[MIT SciAgents](https://github.com/lamm-mit/SciAgentsDiscovery)

## License

本项目基于 [MIT License](./LICENSE) 开源。
