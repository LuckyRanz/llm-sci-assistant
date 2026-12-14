"""Distill bounded, citation-checked native tool calls from three public SciGraph starter papers."""
import argparse
import json
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ["SCIGRAPH_EPHEMERAL_LIBRARY"] = "1"

from research_agent import TOOL_REGISTRY, _call_llm_messages, _call_llm_with_tools, _extract_think_and_clean
from paper_engine import LIBRARY, _build_paper_chunks
from sci_agent import ENGINE_CONFIG, EngineConfig, _load_dotenv

PUBLIC_IDS = ("p-lora-2022", "p-qlora-2023", "p-vllm-2023")
SPECS = [
    (1, "请从第1篇摘一句说明低秩分解怎么做的原文。"),
    (2, "请从第2篇摘一句关于显存占用或量化策略的描述。"),
    (3, "我需要第3篇对缓存分配方法的说明，给一条可以引用的原句。"),
    (1, "第1篇对在线切换适配器有什么限制？请只摘录库中依据。"),
    (2, "第2篇提到怎样的训练速度代价？摘录一条相关依据。"),
    (3, "第3篇在低并发下有什么限制？返回一条限制的原文。"),
    (1, "想核实第1篇的适用范围，从其研究问题或实验材料中找一句。"),
    (2, "我正在核对模型微调范围，第2篇里哪一句谈到了目标层？"),
]
ALLOWED = ("list_library_papers", "search_paper_sections", "compare_selected_papers")


def msg(role, content):
    return {"role": role, "content": content}


def check_call(name, args, n_papers, allowed=None):
    if name not in TOOL_REGISTRY or (allowed is not None and name not in allowed) or not isinstance(args, dict):
        raise ValueError("unknown tool or invalid arguments")
    schema = TOOL_REGISTRY[name].parameters
    if set(args) - set(schema["properties"]) or set(schema.get("required", [])) - set(args):
        raise ValueError("missing or unexpected argument")
    for key, value in args.items():
        spec = schema["properties"][key]
        kind = spec["type"]
        if type(value) is not {"string": str, "integer": int, "array": list}[kind]:
            raise ValueError("invalid argument type")
        if kind == "string" and not value.strip():
            raise ValueError("empty string argument")
        if "enum" in spec and value not in spec["enum"]:
            raise ValueError("invalid enum value")
        if key == "paper_indices" and any(type(i) is not int or not 1 <= i <= n_papers for i in value):
            raise ValueError("paper index outside this selection")
        if key == "top_k" and not 1 <= value <= 8 or key == "max_results" and not 1 <= value <= 6:
            raise ValueError("tool limit outside its supported range")


def tool_schemas(names):
    return json.dumps([TOOL_REGISTRY[n].openai_tool_spec()["function"] for n in names], ensure_ascii=False)


def library_prompt(papers):
    titles = "\n".join(f"[{i}] {p['title']}" for i, p in enumerate(papers, 1))
    return "你是科研助手。按需调用工具，依据工具返回的文献作答。每条结论注明文献编号。\n当前文献\n" + titles


def distill(papers, index, question):
    sys_msg = library_prompt(papers)
    messages = [msg("system", sys_msg), msg("user", question)]
    selection = _call_llm_with_tools(messages, [TOOL_REGISTRY[n].openai_tool_spec() for n in ALLOWED], max_tokens=950)
    calls = selection["tool_calls"]
    if selection["protocol"] != "native_function_calling" or not calls or len(calls) > 3:
        raise ValueError("no usable native tool call")
    observations = []
    source = papers[index - 1]
    source_chunks = [c["text"] for c in _build_paper_chunks([source])]
    ctx = {"papers": papers, "user_message": question, "session_id": "teacher-data"}
    for call in calls:
        name, args = call["name"], call["arguments"]
        check_call(name, args, len(papers), ALLOWED)
        result = TOOL_REGISTRY[name].call(args, ctx)
        if not result.get("ok"):
            raise ValueError("tool execution failed")
        obs = str(result["observation"])[:2600]
        messages.extend([msg("function_call", json.dumps({"name": name, "arguments": args}, ensure_ascii=False)),
                         msg("observation", obs)])
        observations.append(obs)
    prompt = (question + "\n以下是实际工具输出。返回一个 JSON 对象，含 cite（整数）和 quote（逐字复制的一条相关原句，"
              "长度至少 12 字，不带行首编号或省略号）。\n" + "\n".join(observations))
    answer, _ = _call_llm_messages([msg("system", sys_msg), msg("user", prompt)], max_tokens=950, temperature=0)
    _, clean = _extract_think_and_clean(answer)
    if clean.startswith("\x60\x60\x60"):
        clean = clean.removeprefix("\x60\x60\x60json").removeprefix("\x60\x60\x60").removesuffix("\x60\x60\x60").strip()
    item = json.loads(clean)
    if not isinstance(item, dict):
        raise ValueError("invalid quotation format")
    quote = item.get("quote")
    if type(item.get("cite")) is not int or item["cite"] != index or not isinstance(quote, str) or len(quote.strip()) < 12:
        raise ValueError("missing target citation or quote")
    quote = quote.strip()
    if not any(quote in obs for obs in observations) or not any(quote in chunk for chunk in source_chunks):
        raise ValueError("quoted text did not match the observation and cited paper")
    messages.append(msg("assistant", f"「{quote}」[{index}]"))
    return {"task_type": "agent_teacher_distilled", "source_ids": list(PUBLIC_IDS), "model": ENGINE_CONFIG.model_name,
            "tools": tool_schemas(ALLOWED), "messages": messages}


def collect(out_file, count):
    if not 0 < count <= len(SPECS):
        raise ValueError(f"count must be 1..{len(SPECS)}")
    papers = [{p["id"]: p for p in LIBRARY.starter_papers}[k] for k in PUBLIC_IDS]
    result = {"model": ENGINE_CONFIG.model_name, "papers": list(PUBLIC_IDS), "attempts": [], "accepted": []}
    if out_file.exists():
        result = json.loads(out_file.read_text(encoding="utf-8"))
        if result["model"] != ENGINE_CONFIG.model_name or result["papers"] != list(PUBLIC_IDS):
            raise ValueError("Existing results have a different model or corpus")
    for index, question in SPECS:
        if len(result["accepted"]) >= count:
            break
        if any(a["question"] == question for a in result["attempts"]):
            continue
        try:
            row = distill(papers, index, question)
            result["accepted"].append(row)
            status = "accepted"
        except (ValueError, KeyError, TypeError) as exc:
            status = "rejected: " + type(exc).__name__
            if type(exc) is ValueError:
                status += " / " + str(exc)[:120]
        result["attempts"].append({"question": question, "status": status})
        out_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(out_file)
        print(f"{len(result['attempts'])}/{len(SPECS)} {status} | accepted {len(result['accepted'])}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "results" / "teacher_trajectories.json")
    parser.add_argument("--count", type=int, default=4)
    args = parser.parse_args()
    if args.env_file:
        _load_dotenv(args.env_file)
    cfg = EngineConfig()
    if cfg.resolve_active_mode() != "api" or not cfg.api_url.startswith("https://"):
        raise SystemExit("A configured HTTPS Teacher API is required.")
    ENGINE_CONFIG.update(mode="api", api_url=cfg.api_url, api_key=cfg.api_key, model_name=cfg.model_name)
    result = collect(args.out, args.count)
    print(f"Accepted {len(result['accepted'])} of {len(result['attempts'])} candidates")


if __name__ == "__main__":
    main()

