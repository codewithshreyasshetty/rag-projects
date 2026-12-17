import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
from agent import ResearchAgent, grade, plan, route

ROOT = Path(__file__).resolve().parent.parent

class TestAgent(unittest.TestCase):
    def setUp(self):
        self.agent = ResearchAgent(ROOT / "data")

    def test_planner_splits_compound_question(self):
        subs = plan("What was Acme revenue in 2025 and what is the churn rate in 2025?")
        self.assertEqual(len(subs), 2)
        self.assertIn("revenue", subs[0])
        self.assertEqual(len(plan("What is the company focus?")), 1)

    def test_router_picks_tool_by_sub_question(self):
        self.assertEqual(route("What was Acme revenue in 2025"), "database")
        self.assertEqual(route("What is the workflow software market size"), "web")
        self.assertEqual(route("What does the roadmap say about drivers"), "docs")

    def test_evidence_grading_bands(self):
        self.assertEqual(grade(0.9), "A")
        self.assertEqual(grade(0.25), "B")
        self.assertEqual(grade(0.05), "C")
        self.assertEqual(grade(0.0), "none")

    def test_compound_answer_cites_database_and_docs(self):
        r = self.agent.answer(
            "What is Acme headcount in 2025 and what does the roadmap say "
            "about the mobile app for drivers?")
        self.assertIn("239", r["answer"])
        self.assertIn("[db:metrics]", r["citations"])
        self.assertTrue(any(c.startswith("[docs:") for c in r["citations"]))
        self.assertFalse(r["truncated"])

    def test_weak_evidence_triggers_re_retrieval_with_expansion(self):
        r = self.agent.answer("What were Acme earnings in 2025 and how many "
                              "staff did Acme have in 2025?")
        self.assertIn("17.4", r["answer"])   # earnings -> revenue
        self.assertIn("239", r["answer"])    # staff -> headcount
        self.assertTrue(any(e["action"] == "re-retrieve" for e in r["trace"]))

    def test_web_stub_is_labelled_in_citation(self):
        r = self.agent.answer("What is the workflow software market size?")
        self.assertIn("18.6", r["answer"])
        self.assertTrue(any(c.startswith("[web-stub:") for c in r["citations"]))

    def test_step_limit_truncates_and_is_reported(self):
        limited = ResearchAgent(ROOT / "data", max_steps=1, max_cost=20)
        r = limited.answer("What was Acme revenue in 2025 and what is the "
                           "churn rate in 2025?")
        self.assertTrue(r["truncated"])
        self.assertLessEqual(r["steps"], 1)
        self.assertIn("no reliable evidence", r["answer"])

    def test_trace_records_plan_route_and_tool_calls(self):
        r = self.agent.answer("What was Acme revenue in 2025?")
        actions = [e["action"] for e in r["trace"]]
        self.assertEqual(actions[0], "plan")
        self.assertIn("route", actions)
        self.assertIn("tool:database", actions)

    def test_agent_beats_single_pass_baseline_on_compound_question(self):
        q = "What was Acme revenue in 2025 and what is the churn rate in 2025?"
        agent_r, base_r = self.agent.answer(q), self.agent.baseline_answer(q)
        self.assertIn("17.4", agent_r["answer"])
        self.assertNotIn("17.4", base_r["answer"])  # number lives only in the DB

if __name__ == "__main__":
    unittest.main()
