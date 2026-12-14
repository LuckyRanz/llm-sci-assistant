# SciGraph 第 4 步 · AutoDL / JupyterLab

第 4 步将 Qwen2.5-7B-Instruct 训练成科研助手，并比较基座、SFT、DPO、GRPO 在同一批留出题上的表现。工作目录可以使用 AutoDL 的数据盘。模型权重另行提供。

## 从 132 机已有数据接着跑

西北 B 区 132 机已保留 SFT、DPO 和 GRPO 权重，以及四组各 2,436 条经过复核的离线预测。12 月 13 日 01:12 的 AgentBench 断点保存了基座的前 8 项。续跑程序会读取各组现有断点，逐项保存真实模型的结果。

在 JupyterLab 左侧打开 `autodl-tmp`，上传 `scigraph-agentbench-resume.pyz`。准备提交时，先读 `/root/autodl-tmp/scigraph-stage4/runs/agentbench-1213.log` 核对本轮进度。首次提交在终端执行以下命令。

```bash
cd /root/autodl-tmp
ls -lh scigraph-agentbench-resume.pyz && {
  nohup /root/scigraph-venv/bin/python -u "$PWD/scigraph-agentbench-resume.pyz" >> scigraph-stage4/runs/agentbench-1213.log 2>&1 </dev/null &
  echo "后台进程 $!"
}
tail -n 15 -F scigraph-stage4/runs/agentbench-1213.log
```

`Starting base AgentBench with 8/32 tasks saved` 表示程序读到了断点。`9/32 ag09` 表示第一个多跳任务已保存。每组共 32 项、40 轮，四组全部通过结果核验后才会生成 `/root/autodl-tmp/scigraph-stage4-results.zip`。

## 在 JupyterLab 打开项目

在左侧文件栏进入 `/root/autodl-tmp`，点击上传按钮，选择 `SciGraph-stage4-AutoDL.zip`。点击左上角 **＋ → Terminal**，把以下命令粘贴到终端。

```bash
cd /root/autodl-tmp
unzip -q SciGraph-stage4-AutoDL.zip -d scigraph-stage4
cd scigraph-stage4
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
df -h .
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

## 安装训练环境

132 机的实测环境为 Linux、Python 3.12.3、PyTorch 2.8.0+cu128 和一张 24 GB RTX 4090 D。DPO 实测峰值已分配显存为 18.46 GiB。准备磁盘空间时计入原始 7B 权重和单独导出的合并 SFT 权重，两者各约 15 GB，此外还需适配器、优化器和环境空间。

```bash
python -m venv --system-site-packages .venv-stage4
source .venv-stage4/bin/activate
export HF_HOME=/root/autodl-tmp/hf-cache
python -m pip install -r requirements-stage4.txt
python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())"
```

指定本机已有的原版 Hugging Face 格式 7B Instruct 权重目录。目录应含 `config.json`、分词器、权重分片或 safetensors 权重。如需从官方仓库下载，以下命令固定了本次核对过的版本。已有权重时可直接设置 `BASE`。[Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)

```bash
export BASE=/root/autodl-tmp/models/Qwen2.5-7B-Instruct
# 仅在需要下载时执行
# hf download Qwen/Qwen2.5-7B-Instruct --revision a09a35458c702b33eeacc393d103063234e8bc28 --local-dir "$BASE"
ls "$BASE/config.json"
```

## 开始训练并查看结果

在解压目录、已激活的虚拟环境中执行。脚本依次准备数据、检查分词长度、训练 SFT、合并 SFT 权重、从这份合并权重分别训练 DPO 和 GRPO，最后评测四个模型。服务仅监听训练机的回环地址，AgentBench 使用临时论文库。

```bash
mkdir -p runs
nohup bash -c '
  set -e
  python -u scripts/run_stage4.py --base "$BASE" --through merge
  exec python -u scripts/resume_stage4.py --base "$BASE"
' > runs/stage4.log 2>&1 </dev/null &
tail -f runs/stage4.log
```

按 Ctrl+C 可以退出日志查看，后台训练继续运行。上面第一条 Python 命令生成 SFT 和合并权重，第二条使用已在 24 GB 卡上跑完的 DPO 分块实现，再训练 GRPO 并评测。只做 SFT 时，可在第一条 Python 命令中使用 `--through sft`。已完成的阶段会核对模型文件哈希，评测会从已保存的逐题预测接续。续跑时保持相同的软件版本、数据、代码和输出目录。若某阶段在首次保存检查点前中断，保留现有目录，按错误提示处理或指定新的 `--run-dir`。原入口 `run_stage4.py` 支持用 `--grpo-backend transformers` 在独立实验目录运行标准 Transformers GRPO。

| 输出 | 含义 |
|---|---|
| `runs/stage4/experiment.json` | 基座权重哈希、数据、训练代码和软件版本 |
| `runs/stage4/sft`、`merged_sft`、`dpo`、`grpo` | SFT 适配器、合并权重、两个独立的后训练适配器 |
| `runs/stage4/eval/comparison.json` | 四个模型在固定留出输入上的汇总，每个模型目录内有逐题原始输出和评分 |
| `runs/stage4/eval/agentbench_comparison.json` | 四个模型实际调用工具完成 32 题、40 轮 AgentBench 的结果 |

## 实验口径

- **SFT** 用 2,480 条训练、740 条验证样本做监督微调。33 条训练轨迹和 4 条验证轨迹的末尾观察含缺失字段 `None`。本轮保留这些轨迹至最后一个正确的工具调用，并剔除有问题的尾部观察和回答。第 3 步的原始数据和留出集均可追溯。
- **DPO** 用同一训练集中的 1,224 个提示构成偏好对。程序有控制地漏掉三元组、改错关系、错选工具或传入错误原句。这些负例来源于规则构造。每个正例的可验证奖励都高于其负例。数据使用 LLaMA-Factory 的 ShareGPT 偏好格式。[LLaMA-Factory 数据格式](https://github.com/hiyouga/LLaMA-Factory/blob/v0.9.4/data/README.md)
- **GRPO** 从与 DPO 相同的合并 SFT 检查点开始。对同一提示采样 4 份回答。592 题按 JSON 格式、原文实体、三元组集合 F1 打分，632 题按原生工具调用、名称和参数打分。工具题的监督目标是当前历史下的下一次调用，多跳任务的后续动作由后续工具观察决定。两种方法共用提示，生成与训练的计算量另行计量。[TRL GRPO](https://huggingface.co/docs/trl/v0.22.2/grpo_trainer) · [Unsloth GRPO](https://docs.unsloth.ai/get-started/reinforcement-learning-rl-guide/tutorial-train-your-own-reasoning-model-with-grpo)
- **统一离线评测**使用 2,436 个输入。其中 739 个是无标记单句或篇章的图谱抽取，230 个是给定相同历史的下一次工具调用，397 个是引用问答，96 个是速读卡与写作，974 个是旧版带标记的关系抽取。后一项用来衡量旧任务保持情况，与前面的图谱题共享部分原文。写作分反映引用、字段或参考文本重合，需结合人工阅读解释。
- **端到端 AgentBench**随后逐一加载四组真实权重，使用原有评分器、原有 32 题和临时论文库。训练任务与这项评测的计分单位不同。DeepSeek 的历史基线在同一份题集上通过 25/32。
- **本地验证**使用小型随机初始化的 Qwen2 测试模型和 CPU。真实 7B 的质量、速度和 CUDA 显存指标由 AutoDL 实验产生。第 5 步的 Jetson 结果单独记录。

## 从实验归档复现四组对照表

将已核验的 `scigraph-stage4-results.zip` 放到项目根目录，在该目录用以下命令从逐题输出复算离线分数、复核 AgentBench 记录并生成中文对照表。

```bash
python scripts/summarize_stage4_run.py scigraph-stage4-results.zip --out scigraph-stage4-report.md
```
