"""Build unmarked sentences and within-abstract passages from the authors' SciERC JSONL."""
import json
from pathlib import Path

from sci_agent import VALID_RELS

# Only replace generic mentions when an earlier named mention is available in this passage.
GENERIC = {"it", "they", "them", "these", "this", "those", "method", "approach", "model",
           "system", "technique", "algorithm", "framework", "proposed method", "our approach"}


def load_documents(directory: Path):
    splits = {}
    seen_docs, seen_sentences = {}, {}
    for split, filename in [("train", "train"), ("val", "dev"), ("test", "test")]:
        with (directory / f"{filename}.jsonl").open(encoding="utf-8") as src:
            docs = [json.loads(line) for line in src if line.strip()]
        for doc in docs:
            key = doc["doc_key"]
            if key in seen_docs:
                raise ValueError(f"Duplicate document {key} in {seen_docs[key]} and {split}")
            seen_docs[key] = split
            for sentence in doc["sentences"]:
                normalized = " ".join(" ".join(sentence).casefold().split())
                if seen_sentences.setdefault(normalized, split) != split:
                    raise ValueError(f"Overlapping sentence in document {key}")
        splits[split] = docs
    return splits


def passages(doc):
    sentences = doc["sentences"]
    starts = [0]
    for sent in sentences:
        starts.append(starts[-1] + len(sent))
    tokens = [token for sent in sentences for token in sent]
    clusters = {tuple(mention): sorted(tuple(m) for m in cluster)
                for cluster in doc["clusters"] for mention in cluster}

    def span_text(span):
        left, right = span
        if not 0 <= left <= right < len(tokens):
            raise ValueError(f"Out-of-range gold annotation in {doc['doc_key']}")
        return " ".join(tokens[left:right + 1])

    def generic(span):
        words = span_text(span).casefold().split()
        return " ".join(w for w in words if w not in {"the", "a", "an", "our", "proposed", "this"}) in GENERIC

    def make(first, after):
        lo, hi = starts[first], starts[after]
        is_para = after - first > 1
        passage = " ".join(tokens[lo:hi])
        triples = {}
        resolved = 0
        for relations in doc["relations"][first:after]:
            for h0, h1, t0, t1, label in relations:
                if label not in VALID_RELS:
                    raise ValueError(f"Unknown SciERC relation {label}")
                spans = [(h0, h1), (t0, t1)]
                if any(not lo <= a <= b < hi for a,b in spans):
                    raise ValueError(f"Relation outside passage in {doc['doc_key']}")
                for i, span in enumerate(spans):
                    if is_para and generic(span):
                        previous = [m for m in clusters.get(span, ()) if lo <= m[0] <= m[1] < span[0]
                                    and not generic(m)]
                        if previous:
                            spans[i] = previous[0]
                            resolved += 1
                h, t = map(span_text, spans)
                triples.setdefault((h, label, t), (spans[0][0], spans[1][0]))
        gold = [{"head": h, "relation": rel, "tail": t}
                for h, rel, t in sorted(triples, key=lambda key: (triples[key], key))]
        return {"id": f"{doc['doc_key']}:{first}-{after}", "source_id": doc["doc_key"],
                "granularity": "paragraph" if is_para else "sentence", "sentence_range": [first, after],
                "passage": passage, "gold_triples": gold, "num_triples": len(gold),
                "resolved_mentions": resolved}

    for i in range(len(sentences)):
        yield make(i, i + 1)
    for i in range(0, len(sentences), 3):
        after = min(i + 3, len(sentences))
        if after - i >= 2:
            yield make(i, after)

