import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
from multimodal import MultimodalIndex, parse_document, parse_table

ROOT = Path(__file__).resolve().parent.parent

class TestMultimodal(unittest.TestCase):
    def setUp(self):
        self.index = MultimodalIndex()
        for doc in sorted((ROOT / "data").glob("*.md")):
            self.index.add_document(doc)

    def test_parser_keeps_table_whole_with_page_and_label(self):
        parts = parse_document(ROOT / "data/quarterly-report.md")
        tables = [p for p in parts if p.kind == "table"]
        self.assertEqual([t.label for t in tables], ["Table 1", "Table 2"])
        self.assertEqual(tables[1].page, 2)
        header, rows = parse_table(tables[0].text)
        self.assertEqual(header, ["Quarter", "Revenue", "Growth"])
        self.assertEqual(len(rows), 4)  # no row split off into another part

    def test_parser_extracts_figure_descriptions(self):
        parts = parse_document(ROOT / "data/quarterly-report.md")
        figs = [p for p in parts if p.kind == "image"]
        self.assertEqual([f.label for f in figs], ["Figure 1", "Figure 2"])
        self.assertIn("210k", figs[0].text)

    def test_table_question_returns_value_with_table_citation(self):
        r = self.index.answer("What was revenue in the third quarter of 2025?")
        self.assertFalse(r["refused"])
        self.assertIn("4.8", r["answer"])
        self.assertEqual(r["citations"][0]["label"], "Table 1")
        self.assertEqual(r["citations"][0]["page"], 1)

    def test_figure_question_cites_figure_and_page(self):
        r = self.index.answer("Which region has the highest customer satisfaction?")
        self.assertIn("Europe", r["answer"])
        self.assertEqual(r["citations"][0]["label"], "Figure 2")
        self.assertEqual(r["citations"][0]["page"], 2)

    def test_retrieval_can_filter_by_kind(self):
        hits = self.index.retrieve("revenue quarter", kinds=("table",))
        self.assertTrue(hits and all(p.kind == "table" for p, _ in hits))

    def test_refuses_when_evidence_missing(self):
        r = self.index.answer("What is the capital of France?")
        self.assertTrue(r["refused"])

    def test_baseline_drops_images_and_loses_table_values(self):
        base = MultimodalIndex(baseline=True)
        for doc in sorted((ROOT / "data").glob("*.md")):
            base.add_document(doc)
        self.assertTrue(all(p.kind == "text" for p in base.parts))
        r = base.answer("How did monthly active users change from January to June?")
        self.assertNotIn("210k", r["answer"])

if __name__ == "__main__":
    unittest.main()
