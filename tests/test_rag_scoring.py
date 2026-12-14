"""Regression tests for SciGraph retrieval judgments on single- and multi-passage papers."""
import math
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from eval_rag_ablation import evaluate_mode


class RetrievalScoringTest(unittest.TestCase):
    def setUp(self):
        self.single = {"chunk_id": "en::tracking", "paper_id": "tracking"}
        self.method = {"chunk_id": "long::method", "paper_id": "long"}
        self.related = {"chunk_id": "long::related", "paper_id": "long"}
        self.corpus = [self.single, self.method, self.related]

    def score(self, target, order, **kwargs):
        query = {"query": "test", "category": "test", "gold_chunk_id": target["chunk_id"]}
        output = {"results": order, "backends": {}, "ms": 1}
        engine = Mock()
        engine.search.return_value = output
        return evaluate_mode(engine, self.corpus, [query], "dense", **kwargs)

    def test_single_passage_paper_gets_full_credit(self):
        result = self.score(self.single, [self.single, self.related, self.method])
        self.assertEqual(result["paper_hit_at_1"], 100)
        self.assertEqual(result["ndcg_at_5"], 100)

    def test_sibling_first_preserves_paper_hit_but_discounts_exact_chunk(self):
        result = self.score(self.method, [self.related, self.method, self.single])
        expected = (0.25 + 1 / math.log2(3)) / (1 + 0.25 / math.log2(3))
        self.assertEqual(result["paper_hit_at_1"], 100)
        self.assertEqual(result["recall_at_1"], 0)
        self.assertEqual(result["ndcg_at_5"], round(100 * expected, 2))

    def test_benchmark_rejects_ambiguous_or_missing_targets(self):
        with self.assertRaisesRegex(ValueError, "missing from corpus"):
            self.score({"chunk_id": "missing"}, [])
        self.corpus.append(self.single)
        with self.assertRaisesRegex(ValueError, "must be unique"):
            self.score(self.single, [])

    def test_neural_run_rejects_unverified_backend(self):
        with self.assertRaisesRegex(RuntimeError, "local neural embedding"):
            self.score(self.single, [self.single], require_local_neural=True)


if __name__ == "__main__":
    unittest.main()
