"""Translate SciGraph's ShareGPT histories into the native Qwen tool chat format."""
import hashlib
import json
import os
import tempfile
from pathlib import Path

from multitask_scoring import canonical

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return Path(path).read_text(encoding="utf-8-sig")


def load_json(path):
    return json.loads(read_json(path))


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", delete=False, dir=path.parent, suffix=".tmp", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(f.name, path)


def signature(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def native_inputs(messages, schemas):
    native = []
    for m in messages:
        role, text = m["role"], m["content"]
        if role == "observation":
            native.append({"role": "tool", "content": text})
        elif role == "function_call":
            native.append({"role": "assistant", "content": "",
                           "tool_calls": [{"type": "function", "function": json.loads(text)}]})
        else:
            native.append({"role": role, "content": text})
    return native, [{"type": "function", "function": s} for s in schemas]


def render(tokenizer, messages, schemas):
    chat, tools = native_inputs(messages, schemas)
    result = tokenizer.apply_chat_template(chat, tools=tools or None, tokenize=False, add_generation_prompt=True)
    if tools and ("<tools>" not in result or any(t["function"]["name"] not in result for t in tools)):
        raise ValueError("The tokenizer template did not include the offered Qwen tools")
    if any(m["role"] == "tool" for m in chat) and "<tool_response>" not in result:
        raise ValueError("The tokenizer template dropped the tool observations")
    return result


def eval_cases(data, split="test", include_marked=True):
    cases = {}
    def add(task, history, answer, schemas, source):
        key = signature([history, schemas])
        new = {"id": key, "task": task, "messages": history, "target": answer,
               "schemas": schemas, "source_ids": source}
        old = cases.setdefault(key, new)
        if old["target"] != answer:
            raise ValueError("Conflicting targets for the same history: " + key)
    for row in load_json(data / f"multitask_sft_{split}.json"):
        task, msgs = row["task_type"], row["messages"]
        schemas = json.loads(row["tools"]) if row["tools"] else []
        if task.startswith("agent_"):
            for index, step in enumerate(msgs):
                if step["role"] == "function_call":
                    add(task, msgs[:index], step["content"], schemas, row["source_ids"])
        else:
            add(task, msgs[:-1], msgs[-1]["content"], schemas, row["source_ids"])
    if include_marked:
        for row in load_json(data / f"scierc_{split}.json"):
            answer = row["output"]
            add("marked_relation", [{"role":"system","content":row["instruction"]},
                                    {"role":"user","content":row["input"]}],
                answer if isinstance(answer,str) else canonical(answer), [], [])
    return sorted(cases.values(), key=lambda c: (c["task"], c["id"]))


def weight_digest(directory, adapter=False):
    directory = Path(directory)
    if not directory.is_dir():
        raise ValueError(f"Expected a local Hugging Face checkpoint: {directory}")
    pattern = "adapter_model*.safetensors" if adapter else "model*.safetensors"
    paths = sorted(directory.glob(pattern))
    if not paths:
        paths = sorted(directory.glob("adapter_model*.bin" if adapter else "pytorch_model*.bin"))
    if not paths:
        raise ValueError("No weight shards in " + str(directory))
    paths += [directory / ("adapter_config.json" if adapter else "config.json")]
    h = hashlib.sha256()
    for path in paths:
        h.update(path.name.encode())
        with path.open("rb") as f:
            for block in iter(lambda: f.read(8 << 20), b""):
                h.update(block)
    return h.hexdigest()
