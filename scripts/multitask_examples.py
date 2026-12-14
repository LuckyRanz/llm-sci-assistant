"""Supervision for the SciGraph tool registry, evidence-grounded QA and writing tasks."""
import itertools
import json
import random
import re

from distill_agent_trajectories import check_call, library_prompt, msg, tool_schemas
from paper_engine import LIBRARY
from research_agent import TOOL_REGISTRY
from sci_agent import SimpleBM25

CARD_FIELDS = ("title_zh", "zh_summary", "problem", "method", "modules", "datasets", "metrics",
               "strengths", "limitations", "future_work", "tags", "triples")
VAL_CARDS = {"p-scierc-2018", "p-patchtst-2023", "p-ccsds-2019"}
TEST_CARDS = {"p-paperqa2-2024", "p-itransformer-2024", "p-ctcsn-ref"}
TOOL_SPEC = tool_schemas(TOOL_REGISTRY)
STOP = set("a an and are as at be been by can data for from in into is it method model of on or our paper proposed that the their these this to using we which with".split())


def keywords(text):
    return [t for t in re.findall(r"[a-zA-Z][a-zA-Z0-9-]+", text.lower()) if t not in STOP]


def example(task, ids, system, user, answer):
    return {"task_type": task, "source_ids": list(ids), "tools": "",
            "messages": [msg("system", system), msg("user", user), msg("assistant", answer)]}


def visible_cards(split):
    def partition(paper):
        pid = paper["id"]
        return "val" if pid in VAL_CARDS else "test" if pid in TEST_CARDS else "train"
    return [p for p in LIBRARY.starter_papers if partition(p) == split]


def call_msg(name, args, paper_count):
    check_call(name, args, paper_count)
    return msg("function_call", json.dumps({"name": name, "arguments": args}, ensure_ascii=False))


def agent_row(task, ids, messages):
    return {"task_type": task, "source_ids": list(ids), "tools": TOOL_SPEC, "messages": messages}


def build_agent(cards, sentences, seed):
    rng = random.Random(seed)
    rows = []
    # Each reviewed call in these transcripts actually executes against these selected cards.
    # For writing/gap tools which resolve paper IDs internally, select the same ephemeral collection.
    LIBRARY.papers = [dict(p, selected=True) for p in cards]
    for n in (1, 2, 3):
        for group in itertools.combinations(cards, n):
            papers = list(group)
            ids = [p["id"] for p in papers]
            start = msg("system", library_prompt(papers))
            ctx = {"papers": papers, "session_id": "dataset", "user_message": ""}

            def observed(name, args):
                step = call_msg(name, args, n)
                result = TOOL_REGISTRY[name].call(args, ctx)
                if not result.get("ok"):
                    raise ValueError(f"Template tool {name} failed for {ids}")
                return [step, msg("observation", str(result["observation"])[:1800])]

            focus = papers[-1]
            title = focus["title_zh"]
            ref = f"[{n}]"
            question = f"检索《{title}》的方法段，给我一条能追溯的依据。"
            search = observed("search_paper_sections", {"query": focus["method"][:48], "paper_indices": [n],
                                                       "section_category": "method", "top_k": 2})
            # Quote the observation itself instead of asking an unrelated offline planner to write the answer.
            snippets = [s for s in search[-1]["content"].splitlines() if s.strip()]
            quote = next((s for s in snippets if len(s) > 35), snippets[-1]).partition("）：")[-1]
            if not quote:
                quote = snippets[0]
            initial = [start, msg("user", question), *search, msg("assistant", f"{quote} {ref}")]
            rows.append(agent_row("agent_search", ids, initial))
            follow = "刚才那篇还有哪些局限？再查一下，只引用它。"
            limits = observed("search_paper_sections", {"query": focus["limitations"][0][:40],
                                                       "paper_indices": [n], "section_category": "limitations", "top_k": 2})
            limit_lines = limits[-1]["content"].splitlines()
            excerpt = limit_lines[0].split("）：", 1)[-1]
            rows.append(agent_row("agent_coreference", ids, [
                *initial, msg("user", follow), *limits, msg("assistant", f"{excerpt} {ref}")]))
            if n == 1:
                q = f"列出当前选中的文献及其编号，我想确认《{title}》是否在其中。"
                library = observed("list_library_papers", {})
                rows.append(agent_row("agent_library", ids, [start, msg("user", q), *library,
                                                             msg("assistant", library[-1]["content"])]))
                # Stop at the call target for live search. No invented arXiv response is used.
                term = focus["title"]
                rows.append(agent_row("agent_arxiv_plan_only", ids, [start, msg("user",
                    f"请去 arXiv 以 {term} 为关键词找两篇文献。"),
                    call_msg("search_arxiv_papers", {"query": term, "max_results": 2}, n)]))
            if n > 1:
                args = {"paper_indices": list(range(1, n + 1)), "aspect": "limitations"}
                compare = observed("compare_selected_papers", args)
                gap = observed("mine_research_gaps", {"paper_indices": args["paper_indices"]})
                q = "先整理这些论文的局限，然后根据局限提出一个可以验证的研究问题。"
                rows.append(agent_row("agent_compare_gap", ids, [start, msg("user", q), *compare, *gap,
                                          msg("assistant", gap[-1]["content"])]))
                for style, request in [("related_work_en", "英文 Related Work"), ("slides_meeting", "组会汇报大纲")]:
                    asset = observed("generate_writing_asset", {"asset_type": style})
                    rows.append(agent_row("agent_writing", ids, [start, msg("user", f"请基于所选论文生成{request}。"),
                        *asset, msg("assistant", f"已生成{request}。以下是预览。\n{asset[-1]['content']}")]))
    # Gold-observation replay for the expert tool. The provenance is explicit and training never consults test answers.
    by_doc = {}
    for record in sentences:
        if record["num_triples"]:
            by_doc.setdefault(record["source_id"], []).append(record)
    for key, candidates in by_doc.items():
        for r in rng.sample(candidates, min(2, len(candidates))):
            gold = json.dumps({"triples": r["gold_triples"]}, ensure_ascii=False)
            messages = [msg("system", "使用科研工具处理用户提供的原句，依据工具的返回作答。"),
                        msg("user", "请抽取这段文字中的科研关系。\n" + r["passage"]),
                        call_msg("extract_sci_relation", {"sentence": r["passage"]}, 0),
                        msg("observation", gold), msg("assistant", gold)]
            rows.append(agent_row("agent_extract_gold_replay", [key], messages))
    return rows


def build_raft(sentences, seed):
    rng = random.Random(seed)
    candidates = [r for r in sentences if r["num_triples"]]
    bm25 = SimpleBM25([keywords(r["passage"]) for r in candidates])
    rows = []
    relations = {"USED-FOR": "用于", "COMPARE": "与之比较", "PART-OF": "属于哪个整体",
                 "HYPONYM-OF": "是哪一类别的实例", "FEATURE-OF": "是哪一对象的特征",
                 "CONJUNCTION": "与哪一实体并列出现", "EVALUATE-FOR": "用于评价什么"}
    for pos, target in enumerate(candidates):
        h = rng.choice(target["gold_triples"])
        phrase, tail, label = h["head"], h["tail"], h["relation"]
        scores = bm25.get_scores(keywords(phrase + " " + tail)[:12])
        order = sorted(range(len(candidates)), key=scores.__getitem__, reverse=True)
        decoys, seen = [], {target["source_id"]}
        for i in order:
            other = candidates[i]
            if other["source_id"] not in seen and not (phrase.casefold() in other["passage"].casefold()
                                                       and tail.casefold() in other["passage"].casefold()):
                decoys.append(other)
                seen.add(other["source_id"])
            if len(decoys) == 4:
                break
        if len(decoys) < 3:
            continue
        missing = pos % 8 == 0
        misattributed = pos % 8 == 4
        refs = list(decoys) if missing else [target, *decoys[:3]]
        rng.shuffle(refs)
        q = f"依据文档 {target['source_id']} 的片段，实体「{phrase}」的 {label}（{relations[label]}）关系指向谁？"
        context = "\n".join(f"[{i}] {r['source_id']} | {r['passage']}" for i, r in enumerate(refs, 1))
        if missing:
            ans = "当前候选片段未提供所问文档的依据，无法确定该关系。"
            kind = "raft_abstain"
        elif misattributed:
            other = decoys[0]
            q = f"有人把「{phrase} —{label}→ {tail}」归给文档 {other['source_id']}。所给片段支持这个归属吗？"
            ans = (f"文档 {other['source_id']} 的片段 [{refs.index(other)+1}] 不支持这一归属。"
                   f"给出这条关系的是 {target['source_id']} 的片段 [{refs.index(target)+1}]。")
            kind = "raft_misattribution"
        else:
            idx = refs.index(target) + 1
            tails = list(dict.fromkeys(t["tail"] for t in target["gold_triples"] if t["head"] == phrase and t["relation"] == label))
            ans = "、".join(tails) + f" [{idx}]"
            kind = "raft_cited_qa"
        ids = list(dict.fromkeys([target["source_id"], *[r["source_id"] for r in refs]]))
        row = example(kind, ids,
                      "依据给出的科研片段回答，引用片段编号。目标文献无支持证据时明确说明。", q + "\n" + context, ans)
        rows.append(row)
    return rows


def build_replay(cards, docs):
    rows = []
    for p in cards:
        value = {k: p[k] for k in CARD_FIELDS}
        # The curated notes contain facts beyond the abstract. Supply them as evidence instead of training the model to invent them.
        notes = [p["abstract"], p["method"], p["problem"], p["datasets"], p["metrics"], p["zh_summary"],
                 *p["modules"], *p["strengths"], *p["limitations"], p["future_work"], *p["tags"],
                 p["title_zh"], json.dumps(p["triples"], ensure_ascii=False)]
        rows.append(example("replay_reading_card", [p["id"]],
            "将论文和随附的精读笔记整理为科研速读卡。输出 JSON，字段为 " + ", ".join(CARD_FIELDS),
            p["title"] + "\n" + "\n".join(notes), json.dumps(value, ensure_ascii=False)))
    for group in itertools.combinations(cards, 2):
        ids = [p["id"] for p in group]
        notes = "\n".join(f"[{i}] {p['title']}\n{p['abstract']}\n{p['zh_summary']}\n{p['method']}\n"
                          + " ".join(p["limitations"]) for i,p in enumerate(group, 1))
        zh = "\n".join(f"{p['zh_summary']} [{i}] {p['limitations'][0]} [{i}]" for i,p in enumerate(group, 1))
        rows.append(example("replay_related_work_zh", ids, "围绕所给资料写一段带引用的中文相关工作，交代每项工作的局限。",
                            notes, zh))
        p = group[0]
        ans = (f"已有工作报告的限制为「{p['limitations'][0]}」[1]。\n"
               f"待验证的问题是，在该限制出现的条件下，原方法的表现如何变化？"
               "可固定其余条件做对照，报告相同指标和多次运行的波动。")
        rows.append(example("replay_research_gap", ids, "挑选一项有来源的局限，提出一个待验证的问题和对照实验。",
                            notes, ans))
    # Extractive English writing replay drawn from the abstracts, without fabricated author or venue metadata.
    texts = [" ".join(" ".join(s) for s in doc["sentences"]) for doc in docs]
    if len(texts) < 2:
        return rows
    tokenized = [keywords(t) for t in texts]
    bm25 = SimpleBM25(tokenized)
    paired = set()
    for i, doc in enumerate(docs):
        score = bm25.get_scores(list(dict.fromkeys(tokenized[i]))[:22])
        j = max((j for j in range(len(docs)) if j != i), key=score.__getitem__)
        pair = tuple(sorted([i, j]))
        if pair in paired or score[j] <= 0:
            continue
        paired.add(pair)
        ids = [doc["doc_key"], docs[j]["doc_key"]]
        inputs = f"[1] {ids[0]}\n{texts[i]}\n[2] {ids[1]}\n{texts[j]}"
        quotes = [" ".join(ds["sentences"][-1]) for ds in (doc, docs[j])]
        ans = f'The first abstract concludes, “{quotes[0]}” [1]. The second concludes, “{quotes[1]}” [2].'
        rows.append(example("replay_related_work_en", ids,
            "Write an English evidence paragraph for a related-work draft. Quote each abstract’s closing observation with its citation.",
            inputs, ans))
    return rows

