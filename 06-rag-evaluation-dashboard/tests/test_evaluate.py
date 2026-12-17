import json, sys, tempfile, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
from evaluate import (Config, compare_runs, dashboard_html, faithfulness,
                      list_runs, load_corpus, relevance, release_gate,
                      run_evaluation, save_run, score_question)

ROOT = Path(__file__).resolve().parent.parent
THRESHOLDS = json.loads((ROOT / "eval/gate.json").read_text())

class TestEvaluate(unittest.TestCase):
    def setUp(self):
        self.docs = load_corpus(ROOT / "data")
        self.golden = json.loads((ROOT / "eval/golden.json").read_text())

    def test_score_question_hit_recall_mrr(self):
        s = score_question(["faq", "handbook", "faq"], ["handbook", "security"])
        self.assertEqual(s["hit"], 1.0)
        self.assertEqual(s["recall"], 0.5)
        self.assertEqual(s["rr"], 0.5)  # first relevant at rank 2

    def test_faithfulness_flags_unsupported_claims(self):
        ctx = "Employees get 24 days of paid annual leave each year."
        self.assertEqual(faithfulness("Employees get 24 days of leave.", ctx), 1.0)
        self.assertEqual(faithfulness("Employees get free flights to Mars.", ctx), 0.0)
        self.assertEqual(faithfulness("I don't know.", ctx), 1.0)

    def test_relevance_counts_expected_terms(self):
        self.assertEqual(relevance("Reviews happen in June and December.",
                                   ["June", "December"]), 1.0)
        self.assertEqual(relevance("Reviews happen yearly.", ["June", "December"]), 0.0)

    def test_baseline_run_metrics_and_gate_pass(self):
        run = run_evaluation("baseline-k4", self.docs, self.golden, Config(k=4))
        self.assertEqual(run["n_questions"], 12)
        self.assertGreaterEqual(run["metrics"]["hit_rate"], 0.9)
        self.assertTrue(release_gate(run, THRESHOLDS)["passed"])

    def test_k1_regresses_recall_and_fails_gate(self):
        good = run_evaluation("baseline-k4", self.docs, self.golden, Config(k=4))
        bad = run_evaluation("degraded-k1", self.docs, self.golden, Config(k=1))
        cmp = compare_runs(good, bad)
        self.assertIn("recall_at_k", cmp["regressions"])
        self.assertFalse(release_gate(bad, THRESHOLDS)["passed"])

    def test_runs_persist_in_sqlite_and_dashboard_renders(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "runs.db"
            run = run_evaluation("baseline-k4", self.docs, self.golden, Config(k=4))
            run_id = save_run(db, run)
            stored = list_runs(db)
            self.assertEqual(len(stored), 1)
            self.assertEqual(stored[0]["id"], run_id)
            self.assertEqual(stored[0]["metrics"], run["metrics"])
            page = dashboard_html(stored, THRESHOLDS)
            self.assertIn("baseline-k4", page)
            self.assertIn("GATE PASS", page)

if __name__ == "__main__":
    unittest.main()
