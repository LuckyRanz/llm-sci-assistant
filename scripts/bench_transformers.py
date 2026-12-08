import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH = "/root/autodl-tmp/models/Qwen2.5-7B-SciERC-Merged"
print("\n[1/3] 正在测 Transformers 原生 BF16 基线 (并发=1, 512 in / 128 out)...")

tok = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=torch.bfloat16).to("cuda")
model.eval()

# 构造精准 512 tokens 的科研摘要输入
base_text = "In this paper, a novel method to learn intrinsic object structure for robust visual tracking is proposed and evaluated on multiple scientific benchmarks. "
ids = tok.encode(base_text * 40, add_special_tokens=False)[:512]
input_ids = torch.tensor([ids], device="cuda")
attn_mask = torch.ones_like(input_ids)

# 预热 2 次（排除冷启动编译开销）
for _ in range(2):
    with torch.no_grad():
        model.generate(input_ids, attention_mask=attn_mask, min_new_tokens=16, max_new_tokens=16, do_sample=False, pad_token_id=tok.eos_token_id)
torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats()

# 测 TTFT (生成第 1 个 token)
ttfts = []
for _ in range(5):
    t0 = time.perf_counter()
    with torch.no_grad():
        model.generate(input_ids, attention_mask=attn_mask, min_new_tokens=1, max_new_tokens=1, do_sample=False, pad_token_id=tok.eos_token_id)
    torch.cuda.synchronize()
    ttfts.append((time.perf_counter() - t0) * 1000)

# 测 8 次完整 128-token 生成
latencies = []
for _ in range(8):
    t0 = time.perf_counter()
    with torch.no_grad():
        model.generate(input_ids, attention_mask=attn_mask, min_new_tokens=128, max_new_tokens=128, do_sample=False, pad_token_id=tok.eos_token_id)
    torch.cuda.synchronize()
    latencies.append(time.perf_counter() - t0)

avg_ttft = sum(ttfts) / len(ttfts)
avg_lat = sum(latencies) / len(latencies)
p99_lat = sorted(latencies)[-1]
tpot = (avg_lat * 1000 - avg_ttft) / 127
throughput = 128.0 / avg_lat
peak_mem = torch.cuda.max_memory_allocated() / (1024 ** 3)

print(f"Transformers BF16 | 并发=1 | 吞吐: {throughput:.1f} tok/s | TTFT: {avg_ttft:.1f} ms | TPOT: {tpot:.1f} ms | P99: {p99_lat:.2f} s | 峰值显存: {peak_mem:.2f} GB")
