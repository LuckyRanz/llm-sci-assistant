# SciGraph 原版 BGE 检索评测

本实验使用原项目的 64 个问题和 288 个论文段落，对比 BM25、BGE-M3 稠密检索、RRF 融合，以及 RRF 加 BGE-Reranker-v2-M3 重排。各配置保存 Recall@1/3/5、MRR@5、NDCG@5、平均查询延迟与逐题前五名。每种配置先预热一次。测量延迟时使用空闲的计算设备。

## 准备模型

在解压目录或原 SciGraph 项目根目录执行。以下命令使用 AutoDL 第 4 步的 Python 环境。两个模型及分词器共约 4.59 GB，默认从 BAAI 在 Hugging Face 发布的固定版本下载到数据盘。

```bash
source /root/scigraph-venv/bin/activate
python -m pip install --no-cache-dir 'sentence-transformers==5.1.1' 'scikit-learn==1.7.2'
python scripts/run_bge_ablation.py download --models /root/autodl-tmp/models
```

已备好同版本权重时，可将两个完整目录放在模型根目录下，分别命名为 `bge-m3` 和 `bge-reranker-v2-m3`。运行入口会核对模型配置、分词器和权重的文件大小与 SHA-256。文件清单及发布版本保存在 `configs/bge_checkpoints.json`。[BGE-M3 发布仓库](https://huggingface.co/BAAI/bge-m3/tree/5617a9f61b028005a4858fdac845db406aefb181) · [BGE-Reranker-v2-M3 发布仓库](https://huggingface.co/BAAI/bge-reranker-v2-m3/tree/953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e)

## 运行四组评测

```bash
python scripts/run_bge_ablation.py run --models /root/autodl-tmp/models
```

评测阶段从校验过的本地文件加载模型，调用原有评分程序，逐题核对神经检索与重排后端。结果写入 `results/rag_ablation_bge.json`，包含模型版本、软件版本、可用 CUDA 设备和四组逐题排名。包里的 `results/rag_ablation_metrics.json` 是之前在 Windows 上用本地替代检索算法测得的对照。两份报告应具有相同的查询哈希与语料哈希。不同机器上的延迟需分别报告。
