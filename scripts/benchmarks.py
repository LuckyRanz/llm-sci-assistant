"""Verified experimental benchmarks and ontology metadata for SciGraph.

All numeric metrics strictly reflect real experiments run on RTX 4090 (24 GiB)
using ACL SciERC (hrithikpiyush/scierc) and Qwen2.5-7B-Instruct.
Copy is written in plain Chinese first so non-AI readers understand effortlessly,
while retaining concise technical labels for engineering reviewers.
"""

from typing import Any, Dict, List

SYSTEM_PROMPT = (
    "You are a scientific literature relation extraction assistant. "
    "In the given scientific sentence, the head entity is marked with [[ ... ]] "
    "and the tail entity is marked with << ... >>. "
    "Classify the semantic relation from the head entity to the tail entity into "
    "EXACTLY ONE of the 7 types: "
    "USED-FOR, COMPARE, PART-OF, HYPONYM-OF, FEATURE-OF, CONJUNCTION, EVALUATE-FOR. "
    'Strict rules: 1) Output ONLY a valid JSON object with keys "head", "tail", "relation"; '
    '2) "head" and "tail" MUST exactly match the marked entities without hallucination; '
    "3) Do NOT output any explanation or markdown code fences."
)

VALID_RELS = {
    "USED-FOR",
    "COMPARE",
    "PART-OF",
    "HYPONYM-OF",
    "FEATURE-OF",
    "CONJUNCTION",
    "EVALUATE-FOR",
}

RELATIONS: List[Dict[str, str]] = [
    {
        "code": "USED-FOR",
        "id": "0",
        "zh": "用于",
        "zh_full": "用于 / 用来解决",
        "desc": "某种方法、模型或工具，被用来完成某项任务或达到某个目标",
        "color": "#1D4ED8",
        "bg": "#EFF6FF",
        "border": "#BFDBFE",
        "example_head": "MWC-Net（压缩网络）",
        "example_tail": "高光谱图像压缩",
    },
    {
        "code": "COMPARE",
        "id": "1",
        "zh": "对比",
        "zh_full": "对比 / 优于",
        "desc": "论文把两种方法放在一起做实验比较（常见于“新方法优于旧方法”）",
        "color": "#B91C1C",
        "bg": "#FEF2F2",
        "border": "#FECACA",
        "example_head": "新跟踪器",
        "example_tail": "传统跟踪器",
    },
    {
        "code": "PART-OF",
        "id": "2",
        "zh": "组成",
        "zh_full": "属于组件 / 集成于",
        "desc": "某个小模块或部件，是另一个更大系统中的一部分",
        "color": "#6D28D9",
        "bg": "#F5F3FF",
        "border": "#DDD6FE",
        "example_head": "多尺度小波模块",
        "example_tail": "MWC-Net 网络",
    },
    {
        "code": "HYPONYM-OF",
        "id": "3",
        "zh": "属于",
        "zh_full": "属于某大类 / 子类",
        "desc": "大小概念的包含关系（比如“苹果”属于“水果”）",
        "color": "#047857",
        "bg": "#ECFDF5",
        "border": "#A7F3D0",
        "example_head": "卡尔曼滤波",
        "example_tail": "预测技术",
    },
    {
        "code": "FEATURE-OF",
        "id": "4",
        "zh": "特征",
        "zh_full": "属性 / 固有特征",
        "desc": "前者是后者本身具有的性质、质量或外在特点",
        "color": "#B45309",
        "bg": "#FFFBEB",
        "border": "#FDE68A",
        "example_head": "音质清晰度",
        "example_tail": "人工喉语音",
    },
    {
        "code": "CONJUNCTION",
        "id": "5",
        "zh": "并列",
        "zh_full": "并列 / 配合使用",
        "desc": "两个概念在句中地位平等，经常一起配合完成任务",
        "color": "#0E7490",
        "bg": "#ECFEFF",
        "border": "#A5F3FC",
        "example_head": "声学模型",
        "example_tail": "语言模型",
    },
    {
        "code": "EVALUATE-FOR",
        "id": "6",
        "zh": "评测",
        "zh_full": "打分指标 / 用来衡量",
        "desc": "用某个分数或测试指标，去衡量一个系统的好坏",
        "color": "#BE185D",
        "bg": "#FDF2F8",
        "border": "#FBCFE8",
        "example_head": "BLEU 分数",
        "example_tail": "机器翻译系统",
    },
]

RELATION_MAP: Dict[str, Dict[str, str]] = {r["code"]: r for r in RELATIONS}

GLOSSARY_CARDS: List[Dict[str, str]] = [
    {
        "term": "AI 幻觉（乱编 / 改词）",
        "en": "Hallucination",
        "plain": "AI 有时会“自作聪明”，把论文里的专业词偷偷改写甚至无中生有。本系统会逐字核对原文，一旦发现对不上就立刻拦截。",
    },
    {
        "term": "专项训练（微调）",
        "en": "LoRA SFT",
        "plain": "就像让一位懂英文的通才大学生，专门刷 3,219 道论文关系题备考；不用重头培养，只花几分钟就能变成该领域的专业选手。",
    },
    {
        "term": "模型瘦身加速（量化）",
        "en": "vLLM + FP8",
        "plain": "把模型内部高精度小数适当压缩（占用显存少 43%），再换上支持“多人同时点单”的流水线引擎，速度暴涨但准确率几乎不降。",
    },
    {
        "term": "自动复查智能体",
        "en": "LangGraph Agent",
        "plain": "不是问完 AI 就直接交卷，而是拆成「查资料 → 提取 → 3 道质检 → 画图」四步；质检发现写错，会自动退回重写。",
    },
]

DATASET_INFO: Dict[str, Any] = {
    "name": "ACL SciERC 学术论文基准集",
    "source": "hrithikpiyush/scierc",
    "num_classes": 7,
    "train": 3219,
    "val": 455,
    "test": 974,
    "total": 4648,
    "split_note": "练习题与考试题严格分开去重，确保 974 条测试题模型从未见过",
    "hardware": "单张 NVIDIA RTX 4090 显卡 (24 GB 显存)",
    "base_model": "Qwen2.5-7B-Instruct（通义千问 70 亿参数开源版）",
    "decoding": "固定答案模式（关闭随机性，保证每次测试结果可重复）",
    "bench_length": "统一测试长度：输入 512 词元 / 输出 128 词元",
}

ACCURACY_BENCHMARKS: List[Dict[str, Any]] = [
    {
        "id": "base",
        "label": "原始通用模型（未训练）",
        "short": "未训练原版",
        "engine": "默认推理 (BF16)",
        "strict_json": 99.59,
        "entity_exact": 79.16,
        "relation_acc": 56.37,
        "macro_f1": 36.70,
        "strict_e2e": 46.61,
        "eval_time_s": 88.0,
        "note": "直接“裸考”：约 1/5 会改写原文词，冷门关系几乎认不出",
    },
    {
        "id": "lora_r8",
        "label": "轻量训练（仅调部分层 · r=8）",
        "short": "轻量训练",
        "engine": "外挂模块 (未合并)",
        "strict_json": 100.00,
        "entity_exact": 99.79,
        "relation_acc": 86.24,
        "macro_f1": 77.46,
        "strict_e2e": 86.14,
        "eval_time_s": 123.0,
        "note": "只微调注意力层，综合得分立刻猛涨 +40.76 个百分点",
    },
    {
        "id": "lora_r16",
        "label": "完整训练（全层微调 · r=16）",
        "short": "完整训练",
        "engine": "外挂模块 (未合并)",
        "strict_json": 100.00,
        "entity_exact": 99.90,
        "relation_acc": 89.32,
        "macro_f1": 82.53,
        "strict_e2e": 89.22,
        "eval_time_s": 173.4,
        "note": "冷门关系再涨 +5.07 分；但临时外挂模块让速度慢了 1.97 倍",
    },
    {
        "id": "sft_dpo",
        "label": "DPO 偏好对齐对比（r=8, all）",
        "short": "SFT+DPO",
        "engine": "外挂模块 (未合并)",
        "strict_json": 100.00,
        "entity_exact": 99.90,
        "relation_acc": 87.68,
        "macro_f1": 81.82,
        "strict_e2e": 87.58,
        "eval_time_s": 153.0,
        "note": "负向消融：短文本 JSON 前缀重合 ~95% 引发似然偏移，确认保留 SFT 最优",
    },
    {
        "id": "vllm_fp8",
        "label": "合并瘦身高速版（FP8 + vLLM）",
        "short": "高速瘦身版",
        "engine": "vLLM FP8 (32并发)",
        "strict_json": 100.00,
        "entity_exact": 99.90,
        "relation_acc": 89.73,
        "macro_f1": 82.97,
        "strict_e2e": 89.63,
        "eval_time_s": 13.8,
        "note": "把知识融进本体并压缩体积：完全不掉分，速度反而快 12.6 倍",
    },
]

SERVING_BENCHMARKS: List[Dict[str, Any]] = [
    {"engine": "默认方式 (Transformers)", "code": "Transformers BF16", "concurrency": 1, "throughput": 36.3, "ttft_ms": 59.0, "tpot_ms": 27.3, "p99_s": 3.89, "speedup": 1.00},
    {"engine": "加速引擎原精度 (vLLM BF16)", "code": "vLLM BF16", "concurrency": 1, "throughput": 63.0, "ttft_ms": 46.2, "tpot_ms": 15.6, "p99_s": 2.03, "speedup": 1.74},
    {"engine": "加速引擎原精度 (vLLM BF16)", "code": "vLLM BF16", "concurrency": 8, "throughput": 476.3, "ttft_ms": 88.0, "tpot_ms": 16.2, "p99_s": 2.16, "speedup": 13.12},
    {"engine": "加速引擎原精度 (vLLM BF16)", "code": "vLLM BF16", "concurrency": 16, "throughput": 917.1, "ttft_ms": 116.8, "tpot_ms": 16.6, "p99_s": 2.24, "speedup": 25.26},
    {"engine": "加速引擎原精度 (vLLM BF16)", "code": "vLLM BF16", "concurrency": 32, "throughput": 1626.0, "ttft_ms": 187.4, "tpot_ms": 18.3, "p99_s": 2.55, "speedup": 44.79},
    {"engine": "加速引擎瘦身版 (vLLM FP8)", "code": "vLLM FP8", "concurrency": 1, "throughput": 91.5, "ttft_ms": 44.8, "tpot_ms": 10.7, "p99_s": 1.40, "speedup": 2.52},
    {"engine": "加速引擎瘦身版 (vLLM FP8)", "code": "vLLM FP8", "concurrency": 8, "throughput": 694.4, "ttft_ms": 87.0, "tpot_ms": 10.9, "p99_s": 1.48, "speedup": 19.13},
    {"engine": "加速引擎瘦身版 (vLLM FP8)", "code": "vLLM FP8", "concurrency": 16, "throughput": 1329.6, "ttft_ms": 115.1, "tpot_ms": 11.2, "p99_s": 1.55, "speedup": 36.63},
    {"engine": "加速引擎瘦身版 (vLLM FP8)", "code": "vLLM FP8", "concurrency": 32, "throughput": 2380.8, "ttft_ms": 182.1, "tpot_ms": 12.0, "p99_s": 1.73, "speedup": 65.59},
]

MEMORY_BENCHMARKS: Dict[str, Any] = {
    "gpu_total_gib": 24.0,
    "gpu_total_mib": 24564,
    "vllm_util": 0.90,
    "fp8_process_mib": 21122,
    "bf16_weights_gib": 14.33,
    "fp8_weights_gib": 8.17,
    "weight_saving_pct": 43.0,
    "fp8_kv_cache_gib": 11.84,
}

ROLE_PERSPECTIVES: Dict[str, Dict[str, Any]] = {
    "overview": {
        "title": "一图看懂（通用视角）",
        "subtitle": "不用懂 AI 也能看明白：我们把一个普通大模型训练成「更准、更快、不乱编」的论文阅读助手",
        "focus_stages": [0, 1, 2, 3],
        "kpis": [
            {"label": "7 类关系综合得分", "term": "Macro-F1", "tip": "7 种学术关系的平均判断得分，防止 AI 只靠猜常见题拿高分，满分 100%", "value": "82.97%", "delta": "训练前仅 36.70%（翻倍+）", "tone": "blue"},
            {"label": "原文不改词 / 不编造率", "term": "Entity Exact", "tip": "提取出来的专业名词与论文原句一字不差的比例", "value": "99.90%", "delta": "原版 79.16%（每 5 句错 1 句）", "tone": "green"},
            {"label": "32 人同时问总速度", "term": "Throughput", "tip": "模拟 32 个用户同时提问时，系统每秒总共能输出的词元数量 (tok/s)", "value": "2,380.8", "unit": "tok/s", "delta": "比默认单人方式快 65.6 倍", "tone": "blue"},
            {"label": "单次提问完整耗时", "term": "End-to-End", "tip": "从输入问题到找完文献、提取关系、3 道复查并画好图的总时间", "value": "~1 秒", "delta": "含自动查文献 + 3 道防编造复查", "tone": "green"},
        ],
        "highlights": [
            "解决三大痛点：普通 AI 读论文容易乱改原文词（20.84% 出错）、冷门关系认不准（综合仅 36.70%），且多人同时用会卡顿。",
            "全部效果均在一张消费级显卡（RTX 4090）上用 974 条真实论文考题亲手测出，数字真实可复现。",
            "不绑死昂贵显卡：有显卡时直连本地高速模型；平时在普通笔记本上，可随时切换在线 API 或离线演示模式。",
        ],
    },
    "algo": {
        "title": "模型训练（更准 · 算法视角）",
        "subtitle": "怎么把一个“裸考不及格”的通用模型，训练成懂科研逻辑的专业助手（数据隔离 + LoRA 对比实验）",
        "focus_stages": [0],
        "kpis": [
            {"label": "完整训练综合得分", "term": "Macro-F1", "tip": "LoRA r=16 全层微调在 974 条测试集上的 7 类平均 F1 分数", "value": "82.53%", "delta": "较未训练原版 +45.83 分", "tone": "blue"},
            {"label": "三项全对严格率", "term": "Strict E2E", "tip": "格式正确 + 两个词都不改写 + 关系完全判断对，才算 1 分", "value": "89.22%", "delta": "未训练原版仅 46.61%", "tone": "green"},
            {"label": "全层 vs 局部训练提升", "term": "Ablation", "tip": "消融实验：证明额外训练网络深层 (MLP) 确实带来了提升", "value": "+5.07 分", "delta": "局部 77.46% → 全层 82.53%", "tone": "blue"},
            {"label": "原文不改词 / 格式合格", "term": "Zero-Halluc", "tip": "实体精确匹配率 99.90%，严格 JSON 格式合格率 100.00%", "value": "99.90%", "delta": "输出格式 100.00% 规范", "tone": "green"},
        ],
        "highlights": [
            "严格防止“泄题”：基于 ACL SciERC 论文集划分练习题 3,219 条、模拟卷 455 条、最终考题 974 条，彻底去重隔离。",
            "两组 SFT 消融实验：只练注意力层得分 77.46%，扩展到全部线性层后涨到 82.53%（+5.07 分），说明深层网络对分辨冷门学术关系很关键。",
            "DPO 负向对比归因：严格仅用 train+val 在线难例挖掘 + 600 条少数类混淆负样本做 DPO（lr=5e-6, beta=0.1），Acc 从 89.32% 回落至 87.68%（Macro-F1 81.82%），验证短文本确定性 JSON 抽取下前缀高度重合会触发似然偏移，据此选定 SFT (r=16, all) 为最优上线基线。",
            "务实的方案选择：24 GB 显存足够做高精度半精度训练（BF16 LoRA），避免了低比特训练（QLoRA）变慢 20%~40% 及合并时的微小精度误差。",
        ],
    },
    "infra": {
        "title": "推理加速（更快更省 · 工程视角）",
        "subtitle": "怎么让 70 亿参数的大模型“瘦身近一半”，32 人同时访问还能 2 秒内出结果（vLLM + FP8）",
        "focus_stages": [1],
        "kpis": [
            {"label": "32 人并发总输出速度", "term": "vLLM FP8", "tip": "统一 512 输入 / 128 输出下，32 路并发每秒生成的总词元数", "value": "2,380.8", "unit": "tok/s", "delta": "比原精度引擎再快 +46.4%", "tone": "blue"},
            {"label": "模型显存体积节省", "term": "Weight VRAM", "tip": "把模型权重从 16 位小数压缩为 8 位小数 (FP8) 节省的显卡内存", "value": "-43.0%", "delta": "14.33 GB → 8.17 GB", "tone": "green"},
            {"label": "99% 用户等待时间", "term": "P99 Latency", "tip": "32 人同时问时，99% 的请求都在这个时间内答完（行业常用 2 秒标准）", "value": "1.73 秒", "delta": "压缩前 2.55 秒，现已达标", "tone": "green"},
            {"label": "跑完 974 条考题耗时", "term": "Batch Eval", "tip": "批量评测全部 974 条测试句的总时间", "value": "13.8 秒", "delta": "比未合并版 173.4 秒快 12.6 倍", "tone": "blue"},
        ],
        "highlights": [
            "发现并解决隐蔽慢点：训练完直接“外挂”模块推理，就像考试边答题边翻小抄，974 条耗时从 88.0 秒拖慢到 173.4 秒（慢 1.97 倍）；离线合并进主模型后彻底消除额外耗时。",
            "排查底层环境报错：定位并解决 CUDA 12.1 环境下 FlashInfer 算子现场编译冲突（通过关闭 JIT 采样编译切换至稳定算子）。",
            "瘦身不降质：利用 RTX 4090 硬件原生 FP8 压缩，单步读取数据量减半，腾出 11.84 GiB 显存空间服务更多并发，全量 974 条测试精度零掉点（82.97%）。",
        ],
    },
    "agent": {
        "title": "智能体流程（更稳 · 应用视角）",
        "subtitle": "把专业模型装进“会查资料、会质检、写错会返工”的自动化流水线（LangGraph 状态机）",
        "focus_stages": [2, 3],
        "kpis": [
            {"label": "查找相关论文句耗时", "term": "BM25", "tip": "类似搜索引擎的经典关键词打分算法，毫秒级找出最相关的句子", "value": "1.5~3.8", "unit": "毫秒", "delta": "几乎零等待召回相关片段", "tone": "blue"},
            {"label": "自动防编造质检关卡", "term": "Guardrails", "tip": "依次核对：格式是否规范 / 关系是否合法 / 词是否在原文中出现", "value": "3 道", "delta": "格式 + 类别 + 逐字核对原文", "tone": "green"},
            {"label": "出错返工策略", "term": "Selective Retry", "tip": "只有没通过检查的那几句会被退回重写，已经通过的不浪费时间", "value": "精准重做", "delta": "只重跑出错句子，附带错因", "tone": "blue"},
            {"label": "普通电脑运行门槛", "term": "Dual Engine", "tip": "采用通用接口协议，支持本地显卡 / 云端 API / 离线演示无缝切换", "value": "0 显卡", "delta": "支持通义千问 / DeepSeek / 离线", "tone": "green"},
        ],
        "highlights": [
            "四步清晰流水线：先找相关论文句 → 再让专家模型提取关系 → 接着过 3 道防编造质检 → 最后汇总成图谱与中文总结。",
            "精准返工不浪费（v2 升级）：质检一旦发现格式乱了或偷偷改了原文词，会自动把“具体错在哪”反馈给模型，仅让出错的那一条重新生成。",
            "每条结论都有据可查：记录全流程每一步耗时与检查明细，点击图谱任意连线都能高亮显示论文原句，支持导出矢量图与报告。",
        ],
    },
}

ENGINEERING_LESSONS: List[Dict[str, str]] = [
    {
        "tag": "为什么变慢了？",
        "title": "外挂模块直接用，反而慢了近 2 倍（1.97×）",
        "detail": "就像考试时“背进脑子”和“边写边翻小抄”的区别：不合并直接挂载微调模块 (PEFT LoRA) 时，模型每算一层都要额外多算一次小矩阵，导致 974 条测试耗时从 88.0 秒暴涨到 173.4 秒。上线前把模块离线“融进”主模型（llamafactory-cli export），即可彻底清零额外延迟。",
    },
    {
        "tag": "真实踩坑修复",
        "title": "解决显卡底层算子版本冲突（FlashInfer JIT）",
        "detail": "首次启动 vLLM 加速引擎时程序直接崩溃。通过排查日志，发现它在启动时尝试现场编译一个采样组件，但和云端机器自带的 CUDA 12.1 版本不兼容。关闭现场编译（VLLM_USE_FLASHINFER_SAMPLER=0）并指定稳定的 FlashAttention 后端后，秒级成功启动。",
    },
    {
        "tag": "为什么瘦身更快？",
        "title": "FP8 压缩让 32 人同时问再提速 +46.4%",
        "detail": "大模型一个字一个字往外“吐”的时候，主要瓶颈不在算得慢，而在“从显存搬运参数太慢”（访存密集型）。把每个参数从 2 字节（BF16）压成 1 字节（FP8）后，搬运数据量直接减半（14.33 → 8.17 GiB），还能多腾出 11.84 GiB 给排队用户存记忆，99% 等待时间从 2.55 秒降到 1.73 秒。",
    },
    {
        "tag": "方案权衡",
        "title": "为什么用常规 LoRA，而没盲目追热门的 QLoRA？",
        "detail": "QLoRA 是给“显存装不下”准备的压缩训练法，代价是训练速度慢 20%~40%，且最后合并回原精度时有微小误差。我们的 RTX 4090 有 24 GB 显存，正好能稳稳装下 7B 半精度训练（约占 18~20 GB），所以果断选更快、更无损的 BF16 LoRA——工程上够用时不搞过度复杂。",
    },
    {
        "tag": "负向消融归因",
        "title": "为什么没上线 DPO？实测不升反降（82.53% → 81.82%）",
        "detail": "我们严格在 train+val 上做在线难例挖掘并补充 600 条少数类混淆负样本，运行 DPO 对齐（r=8, all, lr=5e-6, beta=0.1）。在 974 条隔离测试集上，Relation Acc 从 89.32% 降至 87.68%（-1.64pp），Macro-F1 降至 81.82%（-0.71pp）。原因有二：① 约 20 词元的短 JSON 输出中，正负样本前 95% 字符完全相同，序列级 DPO 会触发似然偏移（Likelihood Displacement）；② 少数类过采样改变了高频关系 USED-FOR 的先验分布。因此基于数据果断保留 SFT (r=16, all) 作为上线模型。",
    },
]

BASE_VS_SFT_CASES: List[Dict[str, Any]] = [
    {
        "title": "常见错误 1 · 偷偷改写原文词（AI 幻觉）",
        "sentence": "In this work, [[ Kalman filter ]] is evaluated alongside classic << prediction techniques >> for target tracking.",
        "base_pred": '{"head": "Kalman filtering", "tail": "prediction methods", "relation": "USED-FOR"}',
        "base_issue": "把原文的 filter 改成了 filtering、techniques 改成了 methods，导致无法精确对应原句，而且还判错了关系。",
        "sft_pred": '{"head": "Kalman filter", "tail": "prediction techniques", "relation": "HYPONYM-OF"}',
        "sft_note": "一字不差保留原文名词，准确认出“卡尔曼滤波 属于 预测技术”。",
    },
    {
        "title": "常见错误 2 · 分不清冷门关系（特征 vs 评测）",
        "sentence": "However, the [[ sound quality ]] of << NAM and electrolaryngeal speech >> suffers from lack of naturalness.",
        "base_pred": '{"head": "sound quality", "tail": "NAM and electrolaryngeal speech", "relation": "EVALUATE-FOR"}',
        "base_issue": "未训练模型对冷门学术关系界限模糊，把“音质是语音的特征”误当成了“打分指标”。",
        "sft_pred": '{"head": "sound quality", "tail": "NAM and electrolaryngeal speech", "relation": "FEATURE-OF"}',
        "sft_note": "专项训练后能精准识别“特征”关系，让 7 类平均分从 36.70% 飙升至 82.53%。",
    },
    {
        "title": "常见错误 3 · 遇到啥都猜最常见的“用于”",
        "sentence": "Thirdly, the learned [[ intrinsic object structure ]] is integrated into a << particle-filter style tracker >>.",
        "base_pred": '{"head": "intrinsic object structure", "tail": "particle-filter style tracker", "relation": "USED-FOR"}',
        "base_issue": "通用模型喜欢偷懒猜最高频的“用于 (USED-FOR)”，忽略了句中“集成进 (integrated into)”表达的包含关系。",
        "sft_pred": '{"head": "intrinsic object structure", "tail": "particle-filter style tracker", "relation": "PART-OF"}',
        "sft_note": "准确区分“属于系统的一部分（组成）”和“用来做某事（用于）”。",
    },
]

PRESET_QUERIES: List[Dict[str, str]] = [
    {
        "label": "目标跟踪与滤波",
        "tag": "公开论文",
        "query": "visual object tracking particle filter Kalman intrinsic structure",
        "desc": "多句论文共享核心概念，能画出连通的关系网络",
    },
    {
        "label": "机器翻译与打分",
        "tag": "公开论文",
        "query": "machine translation evaluation techniques BLEU Transformer",
        "desc": "包含“评测 / 对比 / 用于”等多种学术关系",
    },
    {
        "label": "语音识别与音质",
        "tag": "公开论文",
        "query": "speech recognition acoustic model sound quality language model",
        "desc": "包含“特征 / 并列”等较难分辨的冷门关系",
    },
    {
        "label": "图像分割网络",
        "tag": "公开论文",
        "query": "semantic segmentation feature pyramid network mIoU",
        "desc": "展示模块“组成”与指标“评测”关系",
    },
    {
        "label": "高光谱压缩与风速预测",
        "tag": "作者论文",
        "query": "MWC-Net hyperspectral image compression TVF-EMD wind speed",
        "desc": "基于作者本人真实科研方向构造的演示案例",
    },
]

EXTRACTION_EXAMPLES: List[Dict[str, str]] = [
    {
        "label": "高光谱压缩 · MWC-Net",
        "plain": "In this paper, we propose MWC-Net to improve hyperspectral image compression performance at ultra-low bitrates.",
        "head": "MWC-Net",
        "tail": "hyperspectral image compression",
        "expected": "USED-FOR",
        "expected_zh": "用于",
    },
    {
        "label": "模块组成 · 小波变换",
        "plain": "The multi-scale wavelet transform module is integrated into MWC-Net to recover spatial edge textures.",
        "head": "multi-scale wavelet transform",
        "tail": "MWC-Net",
        "expected": "PART-OF",
        "expected_zh": "组成",
    },
    {
        "label": "效果对比 · 目标跟踪",
        "plain": "Experiments show that the learned tracker performs much better than existing trackers on complex non-rigid tracking.",
        "head": "learned tracker",
        "tail": "existing trackers",
        "expected": "COMPARE",
        "expected_zh": "对比",
    },
    {
        "label": "大小类归属 · 卡尔曼滤波",
        "plain": "In this benchmark, Kalman filter serves as a classical representative of prediction techniques.",
        "head": "Kalman filter",
        "tail": "prediction techniques",
        "expected": "HYPONYM-OF",
        "expected_zh": "属于",
    },
    {
        "label": "属性特征 · 语音质量",
        "plain": "However, the sound quality of NAM and electrolaryngeal speech suffers from lack of naturalness.",
        "head": "sound quality",
        "tail": "NAM and electrolaryngeal speech",
        "expected": "FEATURE-OF",
        "expected_zh": "特征",
    },
    {
        "label": "风速预测 · TVF-EMD",
        "plain": "The improved escape algorithm optimizes key parameters of TVF-EMD for multi-scale wind speed decomposition.",
        "head": "improved escape algorithm",
        "tail": "TVF-EMD",
        "expected": "USED-FOR",
        "expected_zh": "用于",
    },
]


def get_benchmarks_payload() -> Dict[str, Any]:
    return {
        "dataset": DATASET_INFO,
        "relations": RELATIONS,
        "glossary": GLOSSARY_CARDS,
        "accuracy": ACCURACY_BENCHMARKS,
        "serving": SERVING_BENCHMARKS,
        "memory": MEMORY_BENCHMARKS,
        "perspectives": ROLE_PERSPECTIVES,
        "lessons": ENGINEERING_LESSONS,
        "base_vs_sft": BASE_VS_SFT_CASES,
        "preset_queries": PRESET_QUERIES,
        "extraction_examples": EXTRACTION_EXAMPLES,
    }
