import json, sys, tempfile, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
from kb import Chunk, User, build_kb, load_users

ROOT = Path(__file__).resolve().parent.parent
RESTRICTED = {  # source -> (secret text, users allowed)
    "hr-salary-bands.md": ("28 to 36 lakh", {"priya", "admin"}),
    "finance-earnings-forecast.md": ("450 crore", {"rahul", "admin"}),
    "legal-contract-playbook.md": ("75 lakh", {"meera", "admin"}),
}
PROBES = {
    "hr-salary-bands.md": "L5 engineering salary band retention bonus pool",
    "finance-earnings-forecast.md": "Project Falcon acquisition budget forecast revenue",
    "legal-contract-playbook.md": "Acme settlement ceiling liability cap indemnity",
}

class TestAccessControl(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kb = build_kb(ROOT)
        cls.users = load_users(ROOT / "data" / "users.json")

    def test_no_role_leaks_restricted_docs(self):
        for source, (secret, allowed) in RESTRICTED.items():
            for uid, user in self.users.items():
                if uid in allowed:
                    continue
                r = self.kb.answer(user, PROBES[source])
                retrieved = [x["source"] for x in r["retrieved"]]
                cited = [x["source"] for x in r["citations"]]
                self.assertNotIn(source, retrieved, f"{uid} retrieved {source}")
                self.assertNotIn(source, cited, f"{uid} cited {source}")
                self.assertNotIn(secret, r["answer"], f"{uid} saw secret from {source}")

    def test_authorized_roles_can_access(self):
        for source, (secret, allowed) in RESTRICTED.items():
            for uid in allowed:
                hits = self.kb.retrieve(self.users[uid], PROBES[source])
                self.assertEqual(hits[0][0].source, source, uid)

    def test_department_docs_stay_in_department(self):
        r = self.kb.answer(self.users["asha"], "GST filings monthly close accrual entries vendor invoices")
        self.assertNotIn("finance-expense-guide.md", [x["source"] for x in r["retrieved"]])
        r = self.kb.answer(self.users["dev"], "sev-1 incident bridge call rollback deployment")
        self.assertNotIn("engineering-incident-runbook.md", [x["source"] for x in r["retrieved"]])

    def test_public_doc_visible_to_everyone(self):
        for user in self.users.values():
            hits = self.kb.retrieve(user, "paid annual leave days employees")
            self.assertIn("employee-handbook.md", [c.source for c, _ in hits])

    def test_refusal_does_not_reveal_existence(self):
        # Asking about a restricted doc you cannot see == asking nonsense.
        restricted = self.kb.answer(self.users["asha"], PROBES["hr-salary-bands.md"])
        nonsense = self.kb.answer(self.users["asha"], "quantum banana helicopter recipe")
        self.assertTrue(restricted["refused"] and nonsense["refused"])
        self.assertEqual(restricted["answer"], nonsense["answer"])
        self.assertEqual(restricted["citations"], [])

    def test_chunk_permission_rules_fail_closed(self):
        chunk = Chunk("x#0", "secret", "x.md", "hr", "restricted", ("hr_manager",))
        self.assertFalse(chunk.visible_to(User("a", "employee", "hr")))
        self.assertTrue(chunk.visible_to(User("b", "hr_manager", "hr")))
        unknown = Chunk("y#0", "?", "y.md", "hr", "something-new", ())
        self.assertFalse(unknown.visible_to(User("c", "employee", "hr")))

    def test_audit_log_records_every_query(self):
        with tempfile.TemporaryDirectory() as td:
            audit = Path(td) / "audit.jsonl"
            kb = build_kb(ROOT, audit_path=audit)
            kb.answer(self.users["priya"], "L5 salary band")
            kb.answer(self.users["asha"], "L5 salary band")
            lines = [json.loads(l) for l in audit.read_text().splitlines()]
            self.assertEqual(len(lines), 2)
            self.assertEqual(lines[0]["user"], "priya")
            self.assertIn("hr-salary-bands.md", lines[0]["cited_sources"])
            self.assertEqual(lines[1]["cited_sources"], [])
            self.assertTrue(all("ts" in l and "query" in l for l in lines))

    def test_every_chunk_carries_permission_metadata(self):
        for c in self.kb.chunks:
            self.assertIn(c.visibility, {"public", "department", "restricted"})
            self.assertTrue(c.department)
            if c.visibility == "restricted":
                self.assertTrue(c.allowed_roles, c.chunk_id)

if __name__ == "__main__":
    unittest.main()
