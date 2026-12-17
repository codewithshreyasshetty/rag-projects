import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
from search import HybridSearch, bm25_tokens, vector_tokens

ROOT = Path(__file__).resolve().parent.parent

class TestHybridSearch(unittest.TestCase):
    def setUp(self):
        self.engine = HybridSearch.from_file(ROOT / "data" / "corpus.json")

    def test_tokenizers_treat_codes_differently(self):
        self.assertEqual(vector_tokens("ERR-4021"), ["err"])
        self.assertIn("err-4021", bm25_tokens("ERR-4021"))

    def test_vector_only_misses_exact_code(self):
        ids = [r["id"] for r in self.engine.search("ERR-4021", mode="vector")]
        self.assertNotIn("ERR-4021", ids)

    def test_bm25_finds_exact_code_first(self):
        self.assertEqual(self.engine.search("ERR-4021", mode="bm25")[0]["id"], "ERR-4021")

    def test_rerank_promotes_exact_code_to_first(self):
        hybrid = [r["id"] for r in self.engine.search("ERR-4021", mode="hybrid")]
        reranked = [r["id"] for r in self.engine.search("ERR-4021", mode="hybrid_rerank")]
        self.assertIn("ERR-4021", hybrid)
        self.assertEqual(reranked[0], "ERR-4021")

    def test_keyword_query_ranks_right_doc_first(self):
        top = self.engine.search("wireless headphones noise cancellation",
                                 mode="hybrid_rerank")[0]
        self.assertEqual(top["id"], "SKU-1001")

    def test_rrf_rewards_docs_in_both_rankings(self):
        fused = HybridSearch.rrf([[(1, 9.0), (2, 8.0)], [(2, 9.0), (3, 8.0)]])
        self.assertEqual(fused[0][0], 2)

    def test_unknown_mode_rejected(self):
        with self.assertRaises(ValueError):
            self.engine.search("test", mode="magic")

    def test_empty_query_returns_nothing(self):
        self.assertEqual(self.engine.search("the and of", mode="hybrid_rerank"), [])

if __name__ == "__main__":
    unittest.main()
