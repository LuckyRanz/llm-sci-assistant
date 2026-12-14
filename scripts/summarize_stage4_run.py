"""Render a Chinese comparison only after the returned result archive verifies."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

from verify_stage4_results import ARMS, verify_archive

# The evaluator defines and recomputes all of these per-task summaries.
metrics = (
    ("句子三元组 · 微平均集合 F1", "graph_sentence", "micro_set_f1"),
    ("篇章三元组 · 微平均集合 F1", "graph_paragraph", "micro_set_f1"),
    ("标记实体对 · 七类关系宏平均 F1", "marked_relation", "macro_f1_7"),
    ("工具名称 · 按工具等权 F1", "agent_all", "tool_balanced_name_f1"),
    ("工具参数 · 完全匹配率", "agent_all", "arguments_exact"),
    ("有据问答 · 答案与引用同时命中", "raft_cited_qa", "answer_and_citation"),
    ("证据不足 · 拒答规则通过率", "raft_abstain", "abstention_rule"),
    ("错引纠正 · 归属规则通过率", "raft_misattribution", "attribution_rule"),
    ("速读卡 · 字段完全匹配占比", "replay_reading_card", "card_exact_field_fraction"),
    ("英文相关工作 · 参考文本词元 F1", "replay_related_work_en", "reference_token_f1"),
    ("中文相关工作 · 参考文本词元 F1", "replay_related_work_zh", "reference_token_f1"),
    ("研究空白 · 参考文本词元 F1", "replay_research_gap", "reference_token_f1"),
)


def row(title, count, numbers):
    return "| " + " | ".join([title, str(count), *(f"{v:.2f}%" for v in numbers)]) + " |"


def render(archive):
    summary = verify_archive(archive)
    with ZipFile(archive) as z:
        def read(name):
            return json.loads(z.read(name))
        comparisons = read("eval/comparison.json")
        live = read("eval/agentbench_comparison.json")
        training = {arm: read(f"{arm}/train_results.json") for arm in ("sft", "dpo", "grpo")}
        sft_state = read("sft/trainer_state.json")
        sft_steps = sft_state["global_step"]
        dpo_steps = read("dpo/trainer_state.json")["global_step"]
        grpo_steps = read("grpo/stage4_complete.json")["global_step"]
        dpo_run = read("dpo_execution.json") if "dpo_execution.json" in z.namelist() else None
    lines = ["# SciGraph 第 4 步四组对照",
             "",
             (f"每组评测 {summary['offline_cases_per_arm']:,} 个离线输入，并完成 "
              f"{summary['agent_tasks_per_arm']} 个科研 Agent 任务、共 {summary['agent_turns_per_arm']} 轮。"
              "DPO 与 GRPO 从同一份合并后的 SFT 权重独立训练。四组使用同一分词器、题目和贪心解码设置。"),
             "", "## 留出集结果", "",
             "| 指标 | 题数 | 基座 | SFT | DPO | GRPO |",
             "|---|---:|---:|---:|---:|---:|"]
    for title, group, metric in metrics:
        count = comparisons["base"]["summary"][group]["count"]
        lines.append(row(title, count, [comparisons[a]["summary"][group][metric] * 100 for a in ARMS]))
    lines.extend(["", "工具名称按各工具等权平均，参数指标按输入逐条计分。"
                  "拒答、错引和写作指标采用冻结的规则与参考答案。速读卡、中文相关工作和研究空白各仅有 3 个输入。",
                  "", "## AgentBench 实际调用", "",
                  "| 指标 | 范围 | 基座 | SFT | DPO | GRPO |", "|---|---:|---:|---:|---:|---:|"])
    for title, metric in (("任务通过率", "task_success_rate_pct"), ("工具调用 F1", "tool_f1_pct"),
                          ("拒答陷阱通过率", "trap_abstention_acc_pct")):
        count = "8 题" if metric == "trap_abstention_acc_pct" else "32 题"
        lines.append(row(title, count, [live[a][metric] for a in ARMS]))
    lines.extend(["", "## 训练与核验", "",
                  "| 阶段 | 优化步数 | 训练时长（分钟） | 训练损失 |", "|---|---:|---:|---:|"])
    for name, steps in (("sft", sft_steps), ("dpo", dpo_steps), ("grpo", grpo_steps)):
        t = training[name]
        lines.append(f"| {name.upper()} | {steps} | {t['train_runtime']/60:.2f} | {t['train_loss']:.6f} |")
    best_step, best_loss = sft_state.get("best_global_step"), sft_state.get("best_metric")
    if best_step is not None and best_loss is not None:
        lines.extend(["", f"SFT 训练器按验证损失选中第 {best_step} 步的检查点，验证损失为 {best_loss:.6f}。"])
    if dpo_run:
        peak = dpo_run["attempts"][-1]["peak_allocated_bytes"] / (2**30)
        lines.extend(["", f"DPO 使用分块计算回答概率的实现，PyTorch 已分配显存峰值为 {peak:.2f} GiB。"])
    lines.extend(["", "核验程序校验了官方基座分片、训练谱系、数据划分和阶段完成记录，"
                  "从逐条生成文本复算离线评分，并根据工具调用与原判定记录复核 AgentBench 汇总。",
                  "", f"原始结果归档为 `{archive.name}`，SHA-256 为 `{sha256(archive.read_bytes()).hexdigest()}`。", ""])
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = render(args.archive)
    args.out.write_text(report, encoding="utf-8")
