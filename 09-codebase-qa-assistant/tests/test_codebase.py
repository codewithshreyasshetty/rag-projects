import shutil, sys, tempfile, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
from codebase import CodeIndex, parse_file, tokens

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT / "sample_repo"

class TestCodebase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = CodeIndex()
        cls.stats = cls.index.index_repo(REPO)

    def test_ast_chunks_have_symbol_and_line_metadata(self):
        by_symbol = {c.symbol: c for c in self.index.chunks}
        chunk = by_symbol["verify_webhook_signature"]
        self.assertEqual(chunk.file, "shop/payments.py")
        self.assertEqual(chunk.kind, "function")
        lines = (REPO / "shop/payments.py").read_text().splitlines()
        self.assertIn("def verify_webhook_signature", lines[chunk.start_line - 1])
        self.assertLessEqual(chunk.end_line, len(lines))
        self.assertIn("HMAC", chunk.docstring)

    def test_methods_get_qualified_names(self):
        symbols = {c.symbol for c in self.index.chunks}
        self.assertIn("Order.total_paise", symbols)
        self.assertIn("Product.is_in_stock", symbols)
        kinds = {c.symbol: c.kind for c in self.index.chunks}
        self.assertEqual(kinds["Order"], "class")
        self.assertEqual(kinds["Order.total_paise"], "method")

    def test_identifier_tokenisation(self):
        self.assertEqual(tokens("verify_webhook_signature"), ["verify", "webhook", "signature"])
        self.assertIn("session", tokens("createSessionToken"))

    def test_hybrid_retrieval_finds_exact_symbol(self):
        hits = self.index.retrieve("Where is verify_webhook_signature defined?")
        self.assertEqual(hits[0][0].symbol, "verify_webhook_signature")

    def test_natural_language_question(self):
        hits = self.index.retrieve("How are passwords hashed with a salt?")
        self.assertEqual(hits[0][0].file, "shop/auth.py")
        self.assertEqual(hits[0][0].symbol, "hash_password")

    def test_answer_cites_file_and_lines(self):
        r = self.index.answer("How does checkout reserve stock and charge the card?")
        self.assertFalse(r["refused"])
        self.assertEqual(r["citations"][0]["file"], "shop/api.py")
        self.assertRegex(r["answer"], r"shop/api\.py:\d+-\d+")

    def test_refuses_unrelated_question(self):
        self.assertTrue(self.index.answer("How do I bake sourdough bread?")["refused"])

    def test_incremental_reindex_skips_unchanged(self):
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            shutil.copytree(REPO, repo)
            state = Path(td) / "state.json"
            first = CodeIndex().index_repo(repo, state_path=state)
            self.assertEqual(first["reparsed"], first["files"])
            second = CodeIndex().index_repo(repo, state_path=state)
            self.assertEqual(second["reparsed"], 0)
            self.assertEqual(second["unchanged"], second["files"])
            # Change one file: only it is re-parsed, new symbol appears.
            (repo / "shop/utils.py").write_text(
                (repo / "shop/utils.py").read_text()
                + '\n\ndef truncate(text, limit=80):\n    """Truncate text to a limit."""\n    return text[:limit]\n')
            idx = CodeIndex()
            third = idx.index_repo(repo, state_path=state)
            self.assertEqual((third["changed"], third["reparsed"]), (1, 1))
            self.assertIn("truncate", {c.symbol for c in idx.chunks})
            # Delete a file: its chunks disappear.
            (repo / "shop/utils.py").unlink()
            idx2 = CodeIndex()
            fourth = idx2.index_repo(repo, state_path=state)
            self.assertEqual(fourth["removed"], 1)
            self.assertNotIn("shop/utils.py", {c.file for c in idx2.chunks})

    def test_parse_file_module_chunk(self):
        chunks = parse_file(REPO / "shop/payments.py", REPO)
        self.assertEqual(chunks[0].kind, "module")
        self.assertIn("Payment processing", chunks[0].docstring)

if __name__ == "__main__":
    unittest.main()
