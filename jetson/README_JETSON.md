# SciGraph v4.0 · 16GB Jetson Orin NX 全功能离线一体机部署指南

本目录将 AutoDL 训练完成的 **`SciGraph-Qwen2.5-7B-GRPO`** 四合一科研专家模型部署到 **NVIDIA Jetson Orin NX 16GB（ARM64 · Ampere `SM 8.7` · `102.4 GB/s` 统一内存）**，配合本地 **`BM25 + BGE-M3 + RRF + BGE-Reranker-v2-M3`** 四阶混合检索与 **SSE 流式输出**，实现 **100% 脱离第三方大模型 API 的插电即用科研工作站**。

---

## 一、 在 AutoDL 关机前导出 GGUF 量化权重（约 3~5 分钟）

等第 4 步 `AgentBench` 跑完后，在 AutoDL 终端直接执行：

```bash
cd /root/autodl-tmp/scigraph-stage4
# 1. 顺手备份轻量 LoRA 适配器（仅百余 MB，永久留存）
tar -czvf /root/autodl-tmp/scigraph-7b-adapters.tar.gz -C runs/stage4 sft dpo grpo

# 2. 合并最优 GRPO 权重并一键量化导出 Q4_K_M (~4.4 GiB) 与 Q8_0 (~7.6 GiB)
bash jetson/export_gguf.sh \
  runs/stage4/merged_sft \
  runs/stage4/grpo \
  /root/autodl-tmp/scigraph-gguf
```

将生成的 `scigraph-qwen2.5-7b-grpo-q4_k_m.gguf`（主力推荐，约 `4.4 GiB`）拷入你的 **Jetson Orin NX 16GB**（例如放到 `~/models/` 目录）。

---

## 二、 在 16GB Jetson Orin NX 上一键启动全离线工作站

```bash
# 可选：开启 Orin NX 高性能功耗模式（25W 或 MAXN SUPER）并锁定频率以获得稳定延迟
sudo nvpmodel -m 0
sudo jetson_clocks

# 一键自动编译 CUDA SM 8.7 版 llama-server（首次约 3~5 分钟）并拉起全栈服务
GGUF_PATH=~/models/scigraph-qwen2.5-7b-grpo-q4_k_m.gguf bash jetson/start_jetson_orin.sh
```

启动后，在同一局域网任意电脑或 Jetson 本机浏览器打开 **`http://<Jetson局域网IP>:6006/`**：
- **内存水位**：`7B Q4_K_M (~4.8 GiB)` + `BGE-M3 (~1.1 GiB)` + `BGE-Reranker (~1.1 GiB)` + `Web 服务 (~0.5 GiB)` $\approx$ **`7.5 GiB / 16 GiB`**（留有 8GB+ 安全余量，支持 8K 长上下文）。
- **开启的关键硬件加速特性**：
  - `--jinja`：激活 Qwen2.5 原生工具调用模板，完美驱动 `#compare` 页 7 大科研工具箱；
  - `--cache-reuse 256`：多轮追问自动复用长系统提示词与论文库前缀的 KV Cache，第二轮起首字延迟（TTFT）大幅下降；
  - `-ctk q8_0 -ctv q8_0`：KV Cache 8-bit 量化，长论文全文问答显存减半。

---

## 三、 采集 `tegrastats` 统一内存、延迟与每瓦能效比实测数据（写进简历的硬核实验）

保持服务运行，在 Jetson 另一个终端执行：

```bash
python3 jetson/bench_jetson_tegrastats.py \
  --tag "Jetson Orin NX 16GB · Q4_K_M (25W)" \
  --out_file results/jetson_orin_nx_q4_metrics.json
```

脚本会自动后台采样 `tegrastats`，实测并保存 **统一内存峰值（GiB）、Prefix Cache 冷/热首字延迟对比（ms）、生成速度（`tok/s`）、板载平均功耗（`W`）以及端侧能效比（`tok/s/Watt`）**。若同时拷贝了 `Q8_0` 权重，还可切换 `15W / 25W` 模式跑出一组完整的 **端侧量化精度-延迟-功耗帕累托表**！
