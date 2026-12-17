import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
from rag import RagIndex, chunk_text

ROOT = Path(__file__).resolve().parent.parent

class TestRag(unittest.TestCase):
    def setUp(self):
        self.index = RagIndex()
        for doc in sorted((ROOT / "data").glob("*.txt")):
            self.index.add_document(doc)

    def test_chunking_overlaps_and_covers(self):
        chunks = chunk_text("word " * 400, size=300, overlap=60)
        self.assertGreater(len(chunks), 3)
        self.assertTrue(all(len(c) <= 320 for c in chunks))

    def test_answer_has_citation(self):
        r = self.index.answer("How many days of paid annual leave do employees get?")
        self.assertFalse(r["refused"])
        self.assertIn("24 days", r["answer"])
        self.assertEqual(r["citations"][0]["source"], "company-handbook.txt")

    def test_refuses_when_evidence_missing(self):
        r = self.index.answer("What is the capital of France?")
        self.assertTrue(r["refused"])
        self.assertIn("I don't know", r["answer"])

    def test_retrieval_ranks_right_document_first(self):
        hits = self.index.retrieve("Pro plan cost per month", k=4)
        self.assertEqual(hits[0][0].source, "product-faq.txt")

if __name__ == "__main__":
    unittest.main()
