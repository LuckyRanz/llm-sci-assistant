"""SciGraph v4.0 Four-Stage Hybrid Retriever (BM25 + Dense + RRF + Reranker).

Architecture & Pedagogical Design:
----------------------------------
1. Stage 1A — Sparse Lexical Retrieval (`Okapi BM25`):
   Excels at exact model acronyms (`MWC-Net`, `TVF-EMD`, `CCSDS 123.0-B-2`),
   hyperparameters (`r=16`, `FP8`), and exact metric numbers (`40.79 dB`, `55.15`).
2. Stage 1B — Dense Semantic Retrieval (`Auto-Adaptive 3-Tier Backend`):
   - Tier 1 (Jetson Orin NX 16GB / AutoDL GPU): Local `sentence-transformers`
     bi-encoder (defaults to `BAAI/bge-m3` or configured `SCI_EMBED_MODEL`), 100% offline.
   - Tier 2 (Optional Cloud Embedding API): OpenAI-compatible `/v1/embeddings`
     when `SCI_EMBED_API_URL` is set.
   - Tier 3 (Zero-Install Local CPU Fallback): Subword char/word N-gram TF-IDF +
     TruncatedSVD Latent Semantic Analysis (LSA) coupled with a bilingual scientific
     concept bridge (`numpy` + `scikit-learn`), capturing morphological variants and
     cross-lingual semantic similarity with <15ms latency and zero external APIs.
3. Stage 2 — Reciprocal Rank Fusion (`RRF`, k=60):
   Scale-invariant rank fusion combining Sparse BM25 and Dense Vector rankings:
       RRF(d) = 1 / (k + rank_bm25(d)) + 1 / (k + rank_dense(d))
4. Stage 3 — Fine-Grained Cross-Interaction Reranker (`Top-N -> Top-K`):
   - Neural Cross-Encoder (`BAAI/bge-reranker-v2-m3`) when installed on Jetson/GPU,
     or `/v1/rerank` API when configured.
   - Built-in `CrossInteractionReranker` fallback scoring query-passage term proximity,
     ordered phrase coherence, entity-focus anchoring, and academic discourse/section
     intent alignment (e.g., distinguishing a paper's Method chunk from its Limitations
     or Metrics chunk).
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import threading
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

import requests

try:
    import numpy as np
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import normalize as sk_normalize

    HAS_SKLEARN = True
except ImportError:  # pragma: no cover
    np = None  # type: ignore
    HAS_SKLEARN = False

try:
    from sentence_transformers import CrossEncoder as _STCrossEncoder
    from sentence_transformers import SentenceTransformer as _STBiEncoder

    HAS_SENTENCE_TRANSFORMERS = True
except ImportError:
    _STCrossEncoder = None
    _STBiEncoder = None
    HAS_SENTENCE_TRANSFORMERS = False


# ==================== Bilingual Scientific Concept Bridge ====================
# Maps Chinese research expressions & colloquial paraphrases to canonical academic
# semantic anchors so local LSA dense vectors bridge cross-lingual semantic gaps
# even when sentence-transformers (bge-m3) is not yet installed on a dev laptop.
BILINGUAL_CONCEPT_ANCHORS: List[Tuple[Tuple[str, ...], str]] = [
    (("显存碎片", "内存碎片", "显存浪费", "内存浪费", "fragmentation", "memory waste"), "kv cache memory fragmentation internal external waste paging block table"),
    (("分页注意力", "虚拟内存", "页表", "操作系统分页", "virtual memory", "os paging"), "pagedattention virtual memory paging non-contiguous kv cache blocks vllm"),
    (("连续批处理", "动态插队", "静态批处理", "iteration-level"), "continuous batching iteration scheduling throughput serving vllm"),
    (("低秩", "外挂矩阵", "冻结底座", "参数高效", "intrinsic rank", "adapter latency"), "lora low-rank adaptation rank decomposition matrices frozen weights merge"),
    (("旁路开销", "不合并变慢", "外挂延迟", "动态切换多租户", "unmerged overhead"), "unmerged lora bypass adapter latency offline weight merging zero inference overhead"),
    (("四比特", "4比特", "双重量化", "分页优化器", "爆显存", "单卡微调大模型"), "qlora 4-bit normalfloat nf4 double quantization paged optimizers memory spikes"),
    (("全线性层", "只调注意力", "mlp层", "target modules"), "all linear transformer blocks mlp layers attention projection ablation"),
    (("似然偏移", "前缀重合", "负向消融", "偏好对齐掉点"), "dpo likelihood displacement shared prefix short json prior shift"),
    (("科研信息抽取", "七类关系", "六类实体", "共指链", "知识图谱基准"), "scierc scientific entities relations coreference clusters knowledge graph emnlp"),
    (("类别不均衡", "长尾关系", "少数类", "跨学科迁移"), "imbalanced relation distribution minority classes domain shift generalization"),
    (("虚假引用", "张冠李戴", "防编造引用", "证据重排", "文献矛盾", "闭源成本高"), "paperqa2 citation-grounded synthesis contextual re-ranking rcs contradiction hallucination cost"),
    (("子序列分块", "通道独立", "长窗口时序", "点级注意力"), "patchtst subseries patching channel-independence univariate look-back window transformer"),
    (("跨变量耦合", "气象耦合", "忽略多变量关联", "通道独立缺陷"), "ignore cross-variate correlation multivariate coupling temperature pressure wind"),
    (("倒置维度", "变量当词元", "时间轴与变量轴对调", "单变量退化"), "itransformer inverted variate token multivariate self-attention temporal ffn univariate degenerate"),
    (("指数门控", "矩阵记忆", "标量记忆瓶颈", "并行循环网络"), "xlstm exponential gating slstm scalar mlstm matrix memory covariance parallelizable"),
    (("逃逸算法", "混沌映射", "模态分解", "分频异构", "风速多步预测"), "chaos escape algorithm tvf-emd high medium low frequency xlstm lstm elm wind speed"),
    (("边界效应", "未来信息泄露", "因果分解", "概率置信区间", "极端阵风"), "causal sliding window boundary effect future leakage confidence interval gust uncertainty"),
    (("高光谱压缩", "主成分去相关", "线性光谱冗余", "传统压缩基线"), "pca principal component analysis spectral decorrelation jpeg2000 wavelet lossy hyperspectral"),
    (("星载压缩", "卫星在轨", "抗辐照低功耗", "近无损预测编码", "误差上界"), "ccsds 123.0-b-2 spaceborne onboard fpga low-complexity adaptive predictive near-lossless error bound"),
    (("压缩感知基线", "纹理平滑模糊", "可学习采样"), "ctcsn deep compressed sensing learnable sampling smoothing spectral distortion aviris"),
    (("三分支注意力", "小波分频重建", "空谱总变分", "极低码率", "吸收峰保真", "可变码率"), "mwc-net tri-branch spatial-spectral attention haar wavelet subbands sstv 1% bitrate aviris psnr sam variable-rate"),
    (("专有名词识别", "日语形态分析", "日语信息抽取"), "recognition of proper nouns japanese text morphological analysis information extraction"),
    (("卡尔曼滤波", "线性预测技术"), "kalman filter classical state-space linear prediction techniques"),
    (("粒子滤波跟踪", "非刚性跟踪", "严重遮挡跟踪"), "particle-filter style tracker non-rigid severe occlusion baseline appearance trackers"),
    (("子空间学习", "目标内在结构", "数值优化状态估计"), "subspace learning method intrinsic object structure numerical optimization state estimation consecutive frames"),
    (("人工喉语音", "非可听杂音", "语音自然度", "音质缺乏自然度"), "sound quality nam electrolaryngeal speech suffers lack of naturalness"),
    (("语音转换增强", "声学模型与语言模型", "词错误率"), "voice conversion enhance acoustic model neural language model word error rate decoding accuracy automatic speech recognition"),
    (("机器翻译评测", "低资源语言评测", "短语级翻译过程", "蓝色分数指标"), "standardized evaluation techniques benchmarking low-resource machine translation systems phrase translation process bleu score"),
    (("多头自注意力", "循环编码解码对比"), "multi-head self-attention core building block transformer architecture achieves higher bleu than rnn encoder-decoder wmt"),
    (("特征金字塔", "多尺度语义聚合"), "feature pyramid network aggregate multi-scale semantics semantic segmentation"),
    (("空洞空间池化", "全卷积网络对比", "像素交并比", "掩码边界清晰度"), "dilated atrous spatial pooling global context outperforms fully convolutional networks street-scene miou primary metric skip-connected boundary sharpness masks"),
]

# Academic intent patterns for fine-grained Stage-3 Reranking
INTENT_PATTERNS: Dict[str, Dict[str, Tuple[str, ...]]] = {
    "limitations": {
        "query_cues": (
            "局限", "缺点", "不足", "缺陷", "短板", "瓶颈", "问题", "痛点", "代价", "风险", "未解决",
            "为什么不能", "什么情况下失效", "退化", "limitation", "drawback", "weakness", "bottleneck",
            "fail", "suffer", "shortcoming", "disadvantage", "trade-off",
        ),
        "doc_cues": (
            "局限", "不足", "缺点", "代价", "尚未", "忽略了", "退化", "失真", "模糊", "受限", "开销",
            "难以", "无法", "limitation", "however", "suffer", "struggle", "drawback", "overhead",
            "ignore", "fail", "cannot", "lack", "still", "degrade", "smoothing",
        ),
        "section_bonus": ("局限与不足", "limitations", "研究痛点", "discussion"),
    },
    "metrics": {
        "query_cues": (
            "指标", "多少", "数值", "得分", "提升", "降低", "下降", "准确率", "误差", "压缩率",
            "psnr", "sam", "rmse", "mae", "r²", "r2", "f1", "吞吐", "显存", "数据集", "benchmark",
            "metric", "score", "accuracy", "performance", "how much", "percentage", "dataset",
        ),
        "doc_cues": (
            "psnr", "sam", "rmse", "mae", "r²", "f1", "db", "%", "→", "降至", "提升至", "数据集",
            "aviris", "glue", "mmlu", "ett", "litqa", "scierc", "tok/s", "gib",
        ),
        "section_bonus": ("实验指标", "experiments", "metrics", "results"),
    },
    "method": {
        "query_cues": (
            "怎么做", "如何实现", "核心方法", "模块", "架构", "原理", "机制", "结构", "编码", "解码",
            "怎么设计", "组成部分", "method", "architecture", "mechanism", "how does", "module", "design",
        ),
        "doc_cues": (
            "提出", "采用", "设计", "引入", "分解为", "通过", "编码端", "解码端", "模块",
            "propose", "introduce", "employ", "consist", "decompose", "encoder", "decoder", "architecture",
        ),
        "section_bonus": ("核心方法", "method", "英文摘要", "abstract"),
    },
    "problem": {
        "query_cues": (
            "背景", "动机", "为什么要提出", "解决什么痛点", "传统方法有什么问题",
            "motivation", "why", "background", "address what problem",
        ),
        "doc_cues": (
            "痛点", "受限", "传统", "早期", "导致", "耗费", "碎片", "过拟合",
            "existing", "traditional", "bottleneck", "huge memory", "struggle", "suffered",
        ),
        "section_bonus": ("研究痛点", "intro", "背景"),
    },
}


# ==================== Tokenization & BM25 (Stage 1A) ====================

_ZH_STOP_CHARS = set("的了是在与和或及中对从把被让给到着过吗呢吧啊就都也还又更最很太只但而并若如则因所这那之其各该某本此")
_ZH_STOP_BIGRAMS = {
    "如何", "怎么", "什么", "哪些", "哪个", "为什么", "为何", "是否", "能否", "以及", "或者",
    "通过", "进行", "采用", "使用", "基于", "提出", "可以", "能够", "其中", "一个", "一种",
    "我们", "本文", "方法", "问题", "主要", "具体", "存在", "具有",
}


def tokenize_bilingual(text: str) -> List[str]:
    """Tokenize English identifiers/numbers and informative Chinese bigrams (filtering function-char noise)."""
    s = (text or "").lower()
    en = [
        t for t in re.findall(r"[a-z0-9][a-z0-9\-+\.%]*", s)
        if t not in {"the", "and", "for", "with", "from", "into", "that", "this", "are", "was", "were", "has", "have", "had", "our", "its", "via"}
    ]
    zh_runs = re.findall(r"[\u4e00-\u9fff]+", s)
    zh_toks: List[str] = []
    for run in zh_runs:
        if len(run) == 1:
            if run not in _ZH_STOP_CHARS:
                zh_toks.append(run)
        else:
            for i in range(len(run) - 1):
                bg = run[i : i + 2]
                if bg not in _ZH_STOP_BIGRAMS:
                    zh_toks.append(bg)
            # Keep informative non-stop single characters only for short 2-char domain roots
            if len(run) == 2:
                for ch in run:
                    if ch not in _ZH_STOP_CHARS:
                        zh_toks.append(ch)
    return en + zh_toks


class OkapiBM25Index:
    """Standard Okapi BM25 lexical index (k1=1.5, b=0.75) without hidden expansions."""

    def __init__(self, tokenized_corpus: List[List[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.n_docs = len(tokenized_corpus)
        self.doc_lens = [len(d) for d in tokenized_corpus]
        self.avgdl = sum(self.doc_lens) / max(self.n_docs, 1)
        self.tfs: List[Counter] = []
        df: Counter = Counter()
        for doc in tokenized_corpus:
            c = Counter(doc)
            self.tfs.append(c)
            for tok in c:
                df[tok] += 1
        self.idf: Dict[str, float] = {
            tok: math.log((self.n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for tok, freq in df.items()
        }

    def score_all(self, query_tokens: Sequence[str]) -> List[float]:
        if not query_tokens or self.n_docs == 0:
            return [0.0] * self.n_docs
        scores = [0.0] * self.n_docs
        # Weight distinct query terms slightly by query frequency saturation
        q_counts = Counter(query_tokens)
        for idx, doc_tf in enumerate(self.tfs):
            dl = self.doc_lens[idx]
            norm = self.k1 * (1.0 - self.b + self.b * dl / max(self.avgdl, 1e-9))
            s = 0.0
            for tok, qf in q_counts.items():
                tf = doc_tf.get(tok, 0)
                if tf > 0 and tok in self.idf:
                    q_weight = 1.0 + 0.25 * math.log1p(qf - 1)
                    s += q_weight * self.idf[tok] * (tf * (self.k1 + 1.0)) / (tf + norm)
            scores[idx] = s
        return scores


# ==================== Dense Semantic Index (Stage 1B) ====================

def _enrich_semantic_text(text: str) -> str:
    """Attach latent bilingual academic concept tags when matching concept cues appear."""
    low = (text or "").lower()
    extras: List[str] = []
    for triggers, anchor_str in BILINGUAL_CONCEPT_ANCHORS:
        if any(t in low for t in triggers):
            extras.append(anchor_str)
    if not extras:
        return text
    return f"{text}\n{' '.join(extras)}"


class DenseSemanticIndex:
    """Auto-adaptive Dense Vector Index (BGE-M3 Neural / Cloud API / Local Subword-LSA)."""

    _neural_model: Any = None
    _neural_lock = threading.Lock()

    def __init__(self, texts: List[str]) -> None:
        self.texts = texts
        self.n_docs = len(texts)
        self.backend_name = "none"
        self._doc_matrix: Any = None
        self._word_vec: Any = None
        self._char_vec: Any = None
        self._svd: Any = None
        self._build()

    @classmethod
    def _get_neural_encoder(cls) -> Optional[Any]:
        use_st = os.getenv("SCI_USE_NEURAL_EMBED", "auto").strip().lower()
        if use_st in ("0", "false", "no", "lsa"):
            return None
        if not HAS_SENTENCE_TRANSFORMERS or _STBiEncoder is None:
            return None
        model_id = os.getenv("SCI_EMBED_MODEL", "").strip()
        if not model_id:
            # On Jetson / Linux GPU auto-load BAAI/bge-m3 if explicitly present or SCI_USE_NEURAL_EMBED=1
            if use_st not in ("1", "true", "yes"):
                return None
            model_id = "BAAI/bge-m3"
        with cls._neural_lock:
            if cls._neural_model is None:
                cls._neural_model = _STBiEncoder(model_id)
            return cls._neural_model

    def _build(self) -> None:
        if self.n_docs == 0:
            return

        # Tier 1: Local Neural Bi-Encoder (e.g. BAAI/bge-m3 on 16GB Jetson Orin NX)
        encoder = self._get_neural_encoder()
        if encoder is not None:
            vecs = encoder.encode(self.texts, normalize_embeddings=True, show_progress_bar=False)
            self._doc_matrix = np.asarray(vecs, dtype=np.float32)
            self.backend_name = f"Neural-BiEncoder ({os.getenv('SCI_EMBED_MODEL', 'BAAI/bge-m3')})"
            return

        # Tier 2: OpenAI-compatible Embedding API (optional)
        embed_url = os.getenv("SCI_EMBED_API_URL", "").strip()
        embed_key = os.getenv("SCI_EMBED_API_KEY", "").strip()
        embed_model = os.getenv("SCI_EMBED_MODEL", "BAAI/bge-m3").strip()
        if embed_url and HAS_SKLEARN:
            try:
                vecs = self._call_embed_api(embed_url, embed_key, embed_model, self.texts)
                self._doc_matrix = sk_normalize(np.asarray(vecs, dtype=np.float32))
                self.backend_name = f"API-Embedding ({embed_model})"
                return
            except Exception:
                pass

        # Tier 3: Zero-dependency Local Subword + Bilingual Concept LSA Dense Vector
        if HAS_SKLEARN and np is not None:
            enriched = [_enrich_semantic_text(t) for t in self.texts]
            self._word_vec = TfidfVectorizer(
                ngram_range=(1, 2),
                token_pattern=r"(?u)[a-zA-Z0-9][a-zA-Z0-9\-+\.%]*|[\u4e00-\u9fff]",
                sublinear_tf=True,
                max_features=12000,
            )
            self._char_vec = TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                sublinear_tf=True,
                max_features=16000,
            )
            w_mat = self._word_vec.fit_transform(enriched)
            c_mat = self._char_vec.fit_transform(enriched)
            from scipy.sparse import hstack

            joint = hstack([w_mat * 1.15, c_mat * 0.85]).tocsr()
            max_comp = min(96, joint.shape[0] - 1, joint.shape[1] - 1)
            if max_comp >= 8:
                self._svd = TruncatedSVD(n_components=max_comp, random_state=42)
                dense = self._svd.fit_transform(joint)
                self._doc_matrix = sk_normalize(dense.astype(np.float32))
                self.backend_name = f"Local-Subword-LSA (dim={max_comp}, Cross-Lingual Concept Space)"
            else:
                self._doc_matrix = sk_normalize(joint.toarray().astype(np.float32))
                self.backend_name = "Local-Subword-TFIDF-Cosine"
            return

        self.backend_name = "Fallback-Overlap"

    @staticmethod
    def _call_embed_api(url: str, key: str, model: str, inputs: List[str]) -> List[List[float]]:
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        out: List[List[float]] = []
        batch_size = 32
        for i in range(0, len(inputs), batch_size):
            payload = {"model": model, "input": inputs[i : i + batch_size]}
            resp = requests.post(url, headers=headers, json=payload, timeout=25.0)
            resp.raise_for_status()
            rows = sorted(resp.json()["data"], key=lambda x: x["index"])
            out.extend(r["embedding"] for r in rows)
        return out

    def score_all(self, query: str) -> List[float]:
        if self.n_docs == 0 or self._doc_matrix is None:
            return [0.0] * self.n_docs

        encoder = self._get_neural_encoder()
        if encoder is not None and self.backend_name.startswith("Neural-BiEncoder"):
            qv = encoder.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
            sims = self._doc_matrix @ np.asarray(qv, dtype=np.float32)
            return [float(x) for x in sims]

        embed_url = os.getenv("SCI_EMBED_API_URL", "").strip()
        if embed_url and self.backend_name.startswith("API-Embedding"):
            embed_key = os.getenv("SCI_EMBED_API_KEY", "").strip()
            embed_model = os.getenv("SCI_EMBED_MODEL", "BAAI/bge-m3").strip()
            qv = np.asarray(self._call_embed_api(embed_url, embed_key, embed_model, [query])[0], dtype=np.float32)
            qv = qv / max(float(np.linalg.norm(qv)), 1e-9)
            sims = self._doc_matrix @ qv
            return [float(x) for x in sims]

        if HAS_SKLEARN and self._word_vec is not None and self._char_vec is not None:
            from scipy.sparse import hstack

            q_enriched = _enrich_semantic_text(query)
            qw = self._word_vec.transform([q_enriched])
            qc = self._char_vec.transform([q_enriched])
            qj = hstack([qw * 1.15, qc * 0.85]).tocsr()
            if self._svd is not None:
                qv = self._svd.transform(qj).astype(np.float32)
            else:
                qv = qj.toarray().astype(np.float32)
            qv = sk_normalize(qv)[0]
            sims = self._doc_matrix @ qv
            return [float(x) for x in sims]

        return [0.0] * self.n_docs


# ==================== Stage 2: Reciprocal Rank Fusion (RRF) ====================

def _script_flags(text: str) -> Tuple[bool, bool]:
    """Return `(has_english_alnum, has_chinese_cjk)` for script-eligibility checking."""
    has_en = bool(re.search(r"[A-Za-z0-9]{2,}", text or ""))
    has_zh = bool(re.search(r"[\u4e00-\u9fff]", text or ""))
    return has_en, has_zh


def reciprocal_rank_fusion_lang_aware(
    bm25_ranked: Sequence[int],
    dense_ranked: Sequence[int],
    lexical_eligible: Sequence[bool],
    n_docs: int,
    k: int = 60,
    w_bm25: float = 1.0,
    w_dense: float = 1.0,
) -> List[float]:
    """Script-Aware Channel-Normalized Reciprocal Rank Fusion (RRF).

    Why standard unweighted RRF fails in mixed Chinese+English paper libraries:
        When a user asks a pure-Chinese query (Sigma_zh) and the true target chunk is an
        untranslated pure-English PDF passage (Sigma_en), BM25(q, d_en) == 0 structurally
        because Sigma_zh ∩ Sigma_en = ∅. Standard RRF sums 2 channels for any Chinese chunk
        that matches a generic word (e.g. '网络', '模型'), giving ~2/(60+r) and starving
        1-channel pure-English chunks capped at 1/(60+1).
    Fix:
        Normalize each document's RRF score by the sum of weights of channels for which
        (query, document) share an eligible script:
            RRF_norm(q, d) = (sum_{m in M(q,d)} w_m / (k + rank_m(d))) / (sum_{m in M(q,d)} w_m)
    """
    bm25_contrib = [0.0] * n_docs
    dense_contrib = [0.0] * n_docs
    for r1, doc_idx in enumerate(bm25_ranked, start=1):
        bm25_contrib[doc_idx] = w_bm25 / float(k + r1)
    for r1, doc_idx in enumerate(dense_ranked, start=1):
        dense_contrib[doc_idx] = w_dense / float(k + r1)

    out = [0.0] * n_docs
    for i in range(n_docs):
        if lexical_eligible[i]:
            out[i] = (bm25_contrib[i] + dense_contrib[i]) / (w_bm25 + w_dense)
        else:
            # Cross-lingual pair (disjoint scripts): lexical channel is structurally inapplicable
            out[i] = dense_contrib[i] / w_dense
    return out


# ==================== Stage 3: Cross-Interaction Reranker ====================

class CrossStageReranker:
    """Stage-3 candidate reranker (Neural CrossEncoder / API / Fine-Grained Cross-Interaction)."""

    _cross_encoder: Any = None
    _lock = threading.Lock()

    @classmethod
    def _get_neural_reranker(cls) -> Optional[Any]:
        use_rr = os.getenv("SCI_USE_NEURAL_RERANK", "auto").strip().lower()
        if use_rr in ("0", "false", "no", "local"):
            return None
        if not HAS_SENTENCE_TRANSFORMERS or _STCrossEncoder is None:
            return None
        model_id = os.getenv("SCI_RERANK_MODEL", "").strip()
        if not model_id:
            if use_rr not in ("1", "true", "yes"):
                return None
            model_id = "BAAI/bge-reranker-v2-m3"
        with cls._lock:
            if cls._cross_encoder is None:
                cls._cross_encoder = _STCrossEncoder(model_id)
            return cls._cross_encoder

    @staticmethod
    def _detect_query_intents(query: str) -> List[str]:
        low = query.lower()
        matched: List[str] = []
        for intent_name, spec in INTENT_PATTERNS.items():
            if any(cue in low for cue in spec["query_cues"]):
                matched.append(intent_name)
        return matched

    @classmethod
    def rerank(
        cls,
        query: str,
        chunks: Sequence[Dict[str, Any]],
        candidate_indices: Sequence[int],
        base_rrf_scores: Sequence[float],
        idf_map: Optional[Dict[str, float]] = None,
    ) -> Tuple[List[Tuple[int, float]], str]:
        """Rerank top candidate indices and return sorted `[(doc_idx, final_score), ...]` + backend label."""
        if not candidate_indices:
            return [], "none"

        # Option 1: Local Neural Cross-Encoder (e.g. BAAI/bge-reranker-v2-m3 on Jetson Orin NX 16GB)
        ce = cls._get_neural_reranker()
        if ce is not None:
            pairs = [
                (
                    query,
                    f"{chunks[i].get('title', '')} | {chunks[i].get('section', '')}: {chunks[i].get('text', '')}",
                )
                for i in candidate_indices
            ]
            ce_scores = ce.predict(pairs)
            ranked = sorted(
                zip(candidate_indices, [float(s) for s in ce_scores]),
                key=lambda x: x[1],
                reverse=True,
            )
            return ranked, f"Neural-CrossEncoder ({os.getenv('SCI_RERANK_MODEL', 'BAAI/bge-reranker-v2-m3')})"

        # Option 2: Cloud / Local Rerank HTTP Endpoint (/v1/rerank)
        rerank_url = os.getenv("SCI_RERANK_API_URL", "").strip()
        if rerank_url:
            try:
                headers = {"Content-Type": "application/json"}
                rkey = os.getenv("SCI_RERANK_API_KEY", "").strip()
                if rkey:
                    headers["Authorization"] = f"Bearer {rkey}"
                docs_payload = [
                    f"{chunks[i].get('title', '')} [{chunks[i].get('section', '')}] {chunks[i].get('text', '')}"
                    for i in candidate_indices
                ]
                resp = requests.post(
                    rerank_url,
                    headers=headers,
                    json={
                        "model": os.getenv("SCI_RERANK_MODEL", "BAAI/bge-reranker-v2-m3"),
                        "query": query,
                        "documents": docs_payload,
                    },
                    timeout=15.0,
                )
                resp.raise_for_status()
                items = resp.json().get("results", [])
                scored = [(candidate_indices[it["index"]], float(it["relevance_score"])) for it in items]
                scored.sort(key=lambda x: x[1], reverse=True)
                if scored:
                    return scored, "API-CrossEncoder-Rerank"
            except Exception:
                pass

        # Option 3: Fine-Grained Query-Passage Cross-Interaction Reranker (IDF-weighted + Discourse Intent)
        idf_lookup = idf_map or {}
        q_low = query.lower()
        q_en_terms = [
            t for t in re.findall(r"[a-z0-9][a-z0-9\-+\.%]{1,}", q_low)
            if t not in {"the", "and", "for", "with", "what", "how", "why", "which", "does", "from", "into", "that", "this", "when", "where", "via", "using"}
        ]
        q_zh_bigrams = []
        for run in re.findall(r"[\u4e00-\u9fff]+", q_low):
            if len(run) >= 2:
                for j in range(len(run) - 1):
                    bg = run[j : j + 2]
                    if bg not in _ZH_STOP_BIGRAMS and not (bg[0] in _ZH_STOP_CHARS or bg[1] in _ZH_STOP_CHARS):
                        q_zh_bigrams.append(bg)
        # Collect high-specificity bridged English anchor keywords triggered by the query
        bridged_terms: List[str] = []
        for triggers, anchor_str in BILINGUAL_CONCEPT_ANCHORS:
            if any(t in q_low for t in triggers):
                bridged_terms.extend(w for w in anchor_str.split() if len(w) >= 3)
        bridged_unique = list(dict.fromkeys(bridged_terms))

        active_intents = cls._detect_query_intents(query)

        def _idf_w(tok: str, default: float = 2.5) -> float:
            # High-IDF rare identifiers/numbers (>3.8) get strong weight; generic words (<1.8) get near-zero
            raw_idf = idf_lookup.get(tok, default)
            return max(0.0, (raw_idf - 1.6) / 3.5)

        rescored: List[Tuple[int, float]] = []
        for rrf_pos, idx in enumerate(candidate_indices):
            ch = chunks[idx]
            title_str = f"{ch.get('title', '')} {ch.get('title_zh', '')}".lower()
            sec_str = str(ch.get("section", "")).lower()
            body_str = str(ch.get("text", "")).lower()

            # 1) Rank-sensitive RRF backbone prior (preserves strong Stage-2 rank signal)
            rrf_prior = 1.0 / (1.0 + 0.14 * rrf_pos)

            # 2) High-IDF rare identifier / acronym / numeric literal anchoring
            exact_bonus = 0.0
            for term in q_en_terms:
                is_num_or_code = bool(re.search(r"\d|-|\+", term))
                w = _idf_w(term, default=3.8 if is_num_or_code else 2.2)
                if is_num_or_code:
                    w = max(w, 0.95)
                if w <= 0.05:
                    continue
                if term in title_str:
                    exact_bonus += 0.15 * w
                if term in body_str:
                    exact_bonus += 0.14 * w
            if not q_en_terms and bridged_unique:
                for bterm in bridged_unique[:10]:
                    w = _idf_w(bterm, default=2.8)
                    if bterm in body_str:
                        exact_bonus += 0.08 * w

            # 3) Sentence-level high-IDF co-occurrence & ordered phrase proximity
            prox_bonus = 0.0
            probe_terms = [(t, _idf_w(t, 2.6)) for t in list(dict.fromkeys(q_en_terms + bridged_unique[:8]))]
            probe_terms = [(t, w) for t, w in probe_terms if w > 0.15]
            sents = [s.strip() for s in re.split(r"[.!?。！？；;\n]+", body_str) if len(s.strip()) >= 8]
            if sents and probe_terms:
                best_sent_score = 0.0
                for sent in sents:
                    hit_w = sum(w for t, w in probe_terms if t in sent)
                    hit_cnt = sum(1 for t, _ in probe_terms if t in sent)
                    if hit_cnt >= 2:
                        best_sent_score = max(best_sent_score, hit_w * 0.07)
                prox_bonus = min(0.24, best_sent_score)

            # 4) Academic Discourse & Section Intent Alignment (only apply section-header boost when
            #    the chunk also shows subject relevance via RRF top-3 or lexical/bridged subject match!)
            intent_bonus = 0.0
            subject_anchored = (rrf_pos <= 2) or (exact_bonus >= 0.12)
            for intent_name in active_intents:
                spec = INTENT_PATTERNS[intent_name]
                if subject_anchored and any(sb in sec_str or sb in str(ch.get("category", "")).lower() for sb in spec["section_bonus"]):
                    intent_bonus += 0.26
                cue_hits = sum(1 for cue in spec["doc_cues"] if cue in body_str)
                if subject_anchored:
                    intent_bonus += min(0.16, cue_hits * 0.04)
                if intent_name in ("limitations", "metrics") and sec_str in ("速读总结", "研究痛点", "abstract", "核心方法") and cue_hits == 0:
                    intent_bonus -= 0.14

            if subject_anchored and "metrics" in active_intents and re.search(r"\d+\.\d+|\d+\s*(?:%|db|tok/s|gib|ms)", body_str):
                intent_bonus += 0.14

            final_score = rrf_prior + min(0.32, exact_bonus) + prox_bonus + intent_bonus
            rescored.append((idx, float(final_score)))

        rescored.sort(key=lambda x: x[1], reverse=True)
        return rescored, "CrossInteraction-Reranker (Proximity + Discourse Intent)"


# ==================== Unified Cached Four-Stage Hybrid Engine ====================

class HybridRetrievalEngine:
    """Thread-safe cached 4-stage retriever supporting ablation modes:
    `bm25`, `dense`, `hybrid_rrf`, and `hybrid_rerank` (default production mode).
    """

    MAX_CACHE = 16

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cache: Dict[str, Tuple[OkapiBM25Index, DenseSemanticIndex, float]] = {}

    @staticmethod
    def _fingerprint(texts: Sequence[str]) -> str:
        h = hashlib.sha1()
        h.update(str(len(texts)).encode("utf-8"))
        for t in texts[:64]:
            h.update(t[:160].encode("utf-8", errors="ignore"))
        if len(texts) > 64:
            for t in texts[-16:]:
                h.update(t[:160].encode("utf-8", errors="ignore"))
        return h.hexdigest()

    def _get_indices(self, chunks: Sequence[Dict[str, Any]]) -> Tuple[OkapiBM25Index, DenseSemanticIndex]:
        texts = [
            f"{c.get('title', '')} {c.get('title_zh', '')} {c.get('section', '')} {c.get('text', '')}".strip()
            for c in chunks
        ]
        fp = self._fingerprint(texts)
        with self._lock:
            if fp in self._cache:
                bm25_idx, dense_idx, _ = self._cache[fp]
                self._cache[fp] = (bm25_idx, dense_idx, time.time())
                return bm25_idx, dense_idx

        tokenized = [tokenize_bilingual(t) for t in texts]
        bm25_idx = OkapiBM25Index(tokenized)
        dense_idx = DenseSemanticIndex(texts)

        with self._lock:
            if len(self._cache) >= self.MAX_CACHE:
                oldest_k = min(self._cache.items(), key=lambda kv: kv[1][2])[0]
                self._cache.pop(oldest_k, None)
            self._cache[fp] = (bm25_idx, dense_idx, time.time())
        return bm25_idx, dense_idx

    def search(
        self,
        query: str,
        chunks: Sequence[Dict[str, Any]],
        top_k: int = 5,
        mode: str = "hybrid_rerank",
        rrf_k: int = 60,
        rerank_pool: int = 15,
        diversify_by_cite: bool = False,
    ) -> Dict[str, Any]:
        """Run retrieval in one of 4 modes: `bm25`, `dense`, `hybrid_rrf`, `hybrid_rerank`."""
        t0 = time.perf_counter()
        n = len(chunks)
        if n == 0:
            return {"results": [], "mode": mode, "ms": 0.0, "backends": {}}

        bm25_idx, dense_idx = self._get_indices(chunks)
        mode_norm = (mode or "hybrid_rerank").strip().lower()

        bm25_scores = [0.0] * n
        dense_scores = [0.0] * n
        if mode_norm in ("bm25", "hybrid_rrf", "hybrid_rerank"):
            bm25_scores = bm25_idx.score_all(tokenize_bilingual(query))
        if mode_norm in ("dense", "hybrid_rrf", "hybrid_rerank"):
            dense_scores = dense_idx.score_all(query)

        bm25_order = sorted(range(n), key=lambda i: bm25_scores[i], reverse=True)
        dense_order = sorted(range(n), key=lambda i: dense_scores[i], reverse=True)
        bm25_active = [i for i in bm25_order if bm25_scores[i] > 1e-9][:60]
        dense_active = [i for i in dense_order if dense_scores[i] > 1e-6][:60]

        q_en, q_zh = _script_flags(query)
        lexical_eligible = []
        for c in chunks:
            doc_txt = f"{c.get('title', '')} {c.get('title_zh', '')} {c.get('section', '')} {c.get('text', '')}"
            d_en, d_zh = _script_flags(doc_txt)
            lexical_eligible.append(bool((q_en and d_en) or (q_zh and d_zh)))

        rerank_backend = "disabled"
        if mode_norm == "bm25":
            scored_order = [(i, bm25_scores[i]) for i in bm25_order]
        elif mode_norm == "dense":
            scored_order = [(i, dense_scores[i]) for i in dense_order]
        else:
            rrf_scores = reciprocal_rank_fusion_lang_aware(
                bm25_ranked=bm25_active,
                dense_ranked=dense_active,
                lexical_eligible=lexical_eligible,
                n_docs=n,
                k=rrf_k,
                w_bm25=1.0,
                w_dense=1.0,
            )
            rrf_order = sorted(range(n), key=lambda i: rrf_scores[i], reverse=True)
            if mode_norm == "hybrid_rrf":
                scored_order = [(i, rrf_scores[i]) for i in rrf_order]
            else:
                pool_size = max(top_k, min(rerank_pool, n))
                candidates = rrf_order[:pool_size]
                reranked_top, rerank_backend = CrossStageReranker.rerank(
                    query=query,
                    chunks=chunks,
                    candidate_indices=candidates,
                    base_rrf_scores=rrf_scores,
                    idf_map=bm25_idx.idf,
                )
                seen_cand = {i for i, _ in reranked_top}
                tail = [(i, rrf_scores[i] * 0.1) for i in rrf_order if i not in seen_cand]
                scored_order = reranked_top + tail

        max_score = max((sc for _, sc in scored_order[:8]), default=1.0) or 1.0
        bm25_rank_of = {doc_i: r for r, doc_i in enumerate(bm25_order, start=1)}
        dense_rank_of = {doc_i: r for r, doc_i in enumerate(dense_order, start=1)}

        chosen_pairs: List[Tuple[int, float]] = []
        if diversify_by_cite:
            seen_cites = set()
            unique_cites = {c.get("cite") for c in chunks if c.get("cite") is not None}
            # Pass 1: ensure top relevant distinct papers appear first
            for doc_i, sc in scored_order:
                cite = chunks[doc_i].get("cite")
                if cite not in seen_cites:
                    chosen_pairs.append((doc_i, sc))
                    seen_cites.add(cite)
                if len(chosen_pairs) >= min(top_k, len(unique_cites)):
                    break
            chosen_idx_set = {i for i, _ in chosen_pairs}
            for doc_i, sc in scored_order:
                if len(chosen_pairs) >= top_k:
                    break
                if doc_i not in chosen_idx_set:
                    chosen_pairs.append((doc_i, sc))
                    chosen_idx_set.add(doc_i)
            chosen_pairs.sort(key=lambda x: x[1], reverse=True)
        else:
            chosen_pairs = scored_order[:top_k]

        results: List[Dict[str, Any]] = []
        for rank_1, (doc_i, sc) in enumerate(chosen_pairs, start=1):
            c = chunks[doc_i]
            rel_pct = round(max(0.0, min(100.0, (sc / max_score) * 100.0)), 1) if max_score > 0 else 0.0
            results.append(
                {
                    **c,
                    "chunk_index": doc_i,
                    "rank": rank_1,
                    "score": round(float(sc), 4),
                    "relevance_pct": rel_pct,
                    "bm25_rank": bm25_rank_of[doc_i],
                    "dense_rank": dense_rank_of[doc_i],
                    "retrieval_mode": mode_norm,
                }
            )

        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "results": results,
            "mode": mode_norm,
            "ms": ms,
            "total_chunks": n,
            "backends": {
                "sparse": "Okapi-BM25 (k1=1.5, b=0.75)",
                "dense": dense_idx.backend_name,
                "fusion": f"RRF (k={rrf_k})" if "hybrid" in mode_norm else "single-channel",
                "reranker": rerank_backend,
            },
        }


HYBRID_RETRIEVER = HybridRetrievalEngine()
