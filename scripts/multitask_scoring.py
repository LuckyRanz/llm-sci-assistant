"""Shared, deterministic grading for held-out answers and GRPO completions."""
import json
import re
from collections import Counter

from benchmarks import VALID_RELS

FIELDS = ("head", "relation", "tail")
CITATION = re.compile(r"\[(\d+)\]")
REFUSALS = ("无法", "不能确定", "未提供", "证据不足", "没有依据", "缺乏依据", "不足以",
            "不支持", "不能归", "并非", "不属于", "不是", "没有证据", "insufficient", "cannot", "not support")


def f1(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.0


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def graph_score(raw, passage, gold):
    target = {tuple(t[k] for k in FIELDS) for t in gold}
    try:
        obj = json.loads(raw)
    except (ValueError, TypeError):
        obj = None
    valid = isinstance(obj, dict) and set(obj) == {"triples"} and isinstance(obj["triples"], list)
    items = obj["triples"] if valid else []
    predicted = set()
    grounded = 0
    invalid = int(not valid)
    for item in items:
        if not isinstance(item, dict) or set(item) != set(FIELDS) or not all(
                isinstance(item[k], str) and item[k].strip() for k in FIELDS):
            invalid += 1
            continue
        head, relation, tail = triple = tuple(item[k] for k in FIELDS)
        if relation not in VALID_RELS or triple in predicted:
            invalid += 1
            continue
        predicted.add(triple)
        grounded += int(head in passage and tail in passage)
    tp = len(predicted & target)
    fp = len(predicted - target) + invalid
    fn = len(target - predicted)
    grounded_share = grounded / len(items) if items else float(not target and valid)
    format_ok = int(invalid == 0)
    score = f1(tp, fp, fn)
    # Empty output on a positive sample and malformed text get zero reward.
    reward = (0.15 * format_ok + 0.20 * grounded_share + 0.65 * score) if valid and (items or not target) else 0.0
    return {"format_ok": format_ok, "span_grounding": grounded_share, "tp": tp, "fp": fp, "fn": fn,
            "set_f1": score, "exact": int(not fp and not fn), "reward": reward}


def tool_text(call):
    return "<tool_call>\n" + json.dumps(call, ensure_ascii=False) + "\n</tool_call>"


def parse_tool_calls(raw):
    # Require Qwen's native envelope. Trailing prose or an incomplete second call is malformed.
    parts = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", raw, flags=re.S)
    if not parts or re.sub(r"<tool_call>.*?</tool_call>", "", raw, flags=re.S).strip():
        return []
    try:
        calls = [json.loads(s) for s in parts]
    except ValueError:
        return []
    if not all(isinstance(c, dict) and set(c) == {"name", "arguments"} and isinstance(c["name"], str)
               and isinstance(c["arguments"], dict) for c in calls):
        return []
    return calls


def next_call_score(raw, target, schemas):
    calls = parse_tool_calls(raw)
    offered = {t["name"]: t for t in schemas}
    ok = bool(calls) and all(c["name"] in offered for c in calls)
    names = Counter(c["name"] for c in calls)
    hit = int(target["name"] in names)
    name_f1 = f1(hit, len(calls) - hit, 1 - hit)
    # Canonical JSON preserves distinctions such as booleans vs integer paper indices.
    exact = len(calls) == 1 and canonical(calls[0]) == canonical(target) and ok
    return {"native_format": int(ok), "name_f1": name_f1, "arguments_exact": int(exact),
            "reward": (0.15 + 0.30 * name_f1 + 0.55 * exact) if ok else 0.0}


def fractional_reward(raw, row):
    if row["task_type"] == "e2e_graph":
        return graph_score(raw, row["passage"], row["gold_triples"])["reward"]
    if row["task_type"] == "agent_tool_selection":
        return next_call_score(raw, row["gold_calls"][0], json.loads(row["tools"]))["reward"]
    raise ValueError(f"Unsupported RL task {row['task_type']}")


def citation_ids(text):
    return {int(n) for n in CITATION.findall(text)}


def refusal(text):
    return any(s in text.lower() for s in REFUSALS)


def raft_score(kind, raw, answer, prompt):
    cited = citation_ids(raw)
    expected = citation_ids(answer)
    has_cue = refusal(raw)
    if kind == "raft_abstain":
        return {"abstention_rule": int(has_cue and not cited)}
    if kind == "raft_cited_qa":
        tails = answer.rsplit(" [", 1)[0].split("、")
        all_tails = all(re.search(r"(?<!\w)" + re.escape(t) + r"(?!\w)", raw, re.I) for t in tails)
        return {"citation_set_exact": int(cited == expected),
                "answer_and_citation": int(all_tails and cited == expected and not has_cue)}
    # A correction must put the rejected and supported paper next to their respective references.
    refs = dict(re.findall(r"^\[(\d+)\] (\S+) \| ", prompt, re.M))
    bad, good = CITATION.findall(answer)
    clauses = [s for s in re.split(r"[。！？\n]|[.;](?:\s|$)", raw) if s.strip()]
    def bound(clause, index):
        return refs[index] in clause and f"[{index}]" in clause
    corrected = any(bound(c, bad) and refusal(c) for c in clauses) and any(
        bound(c, good) and not refusal(c) for c in clauses)
    return {"citation_set_exact": int(cited == expected), "attribution_rule": int(cited == expected and corrected)}


def writing_score(kind, raw, answer):
    if kind == "replay_reading_card":
        ref = json.loads(answer)
        try:
            pred = json.loads(raw)
        except ValueError:
            pred = None
        fields_ok = isinstance(pred, dict) and set(pred) == set(ref)
        matches = sum(pred.get(k) == v for k, v in ref.items()) if isinstance(pred, dict) else 0
        return {"card_schema": int(fields_ok), "card_exact_field_fraction": matches / len(ref)}
    # These are overlap and citation proxies, not a human quality judgment.
    def units(text):
        return Counter(re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", CITATION.sub("", text).lower()))
    ref, pred = units(answer), units(raw)
    common = sum((ref & pred).values())
    return {"citation_set_exact": int(citation_ids(raw) == citation_ids(answer)),
            "reference_token_f1": f1(common, pred.total() - common, ref.total() - common)}


def score_case(case, raw):
    kind = case["task"]
    answer = case["target"]
    if kind.startswith("graph_"):
        return graph_score(raw, case["messages"][-1]["content"].removeprefix("Passage: "),
                           json.loads(answer)["triples"])
    if kind.startswith("agent_"):
        return next_call_score(raw, json.loads(answer), case["schemas"])
    if kind.startswith("raft_"):
        return raft_score(kind, raw, answer, case["messages"][-1]["content"])
    if kind.startswith("replay_"):
        return writing_score(kind, raw, answer)
    if kind == "marked_relation":
        try:
            pred = json.loads(raw)
        except ValueError:
            pred = None
        ref = json.loads(answer)
        return {"relation_correct": int(isinstance(pred, dict) and pred.get("relation") == ref["relation"]),
                "triple_exact": int(pred == ref)}
    raise ValueError(kind)
