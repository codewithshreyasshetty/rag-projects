import sqlite3, sys, tempfile, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
from db_chat import (DatabaseChat, build_sample_db, execute_readonly,
                     execute_with_retry, retrieve_schema, validate_sql)

class TestDatabaseChat(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = build_sample_db(Path(self.tmp.name) / "shop.db")
        self.chat = DatabaseChat(self.db)

    def tearDown(self):
        self.tmp.cleanup()

    def test_count_question(self):
        r = self.chat.ask("How many completed orders?")
        self.assertEqual(r["rows"], [[30]])
        self.assertIn("SELECT", r["sql"])

    def test_spending_is_not_pending_status(self):
        r = self.chat.ask("Top 5 customers by spending")
        self.assertNotIn("pending", r["sql"])
        self.assertEqual(r["rows"][0][0], "Lucas Meyer")

    def test_write_intent_blocked_and_db_unchanged(self):
        self.assertEqual(self.chat.ask("Delete all orders")["action"], "blocked")
        self.assertEqual(self.chat.ask("How many orders are there?")["rows"], [[48]])

    def test_validator_blocks_non_select(self):
        for sql in ("DELETE FROM orders", "UPDATE products SET price=0",
                    "DROP TABLE customers", "INSERT INTO orders VALUES (1)",
                    "SELECT * FROM orders; DROP TABLE orders",
                    "SELECT * FROM orders -- comment"):
            with self.assertRaises(ValueError, msg=sql):
                validate_sql(sql)

    def test_validator_caps_limit(self):
        self.assertTrue(validate_sql("SELECT * FROM orders").endswith("LIMIT 100"))
        self.assertIn("LIMIT 100", validate_sql("SELECT * FROM orders LIMIT 9999"))

    def test_readonly_connection_denies_writes(self):
        with self.assertRaises(sqlite3.Error):
            execute_readonly(self.db, "DELETE FROM orders")

    def test_retry_repairs_wrong_column_name(self):
        out = execute_with_retry(self.db, "SELECT customer_name FROM customers LIMIT 3")
        self.assertEqual(len(out["attempts"]), 2)
        self.assertEqual(len(out["rows"]), 3)
        self.assertIn("SELECT name", out["sql"])

    def test_schema_retrieval_finds_products(self):
        self.assertIn("products", retrieve_schema("which products are low on stock"))

    def test_unanswerable_question(self):
        self.assertEqual(self.chat.ask("What is the meaning of life?")["action"], "no_answer")

    def test_explanation_and_sql_shown(self):
        r = self.chat.ask("Revenue by category")
        self.assertIn("category", r["explanation"])
        self.assertEqual(r["rows"][0], ["electronics", 265952.0])

if __name__ == "__main__":
    unittest.main()
