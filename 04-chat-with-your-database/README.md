# 04 — Chat with Your Database

**Level:** Intermediate · RAG Project 04 of 10

Ask questions in plain English, get answers from a SQLite shop database —
with the generated SQL and an explanation always shown, and safety layers
that make it impossible for the chat to modify the database.

## How it works

1. **Schema retrieval** — table/column descriptions for `customers`,
   `products`, `orders`, `order_items` are scored against the question, so
   only relevant schema is used (the step that keeps LLM prompts small on
   wide databases).
2. **SQL generation** — rule/template-based (dependency-free stand-in for an
   LLM): counts, total/average revenue, revenue by category/country/month/
   status, top customers/products, stock checks, filtered lists. Filters
   (status, country, category, month) are extracted from the question.
3. **Read-only validation** — a single `SELECT` only: non-SELECT statements,
   blocked keywords (`DELETE`, `DROP`, …), multiple statements, and SQL
   comments are rejected, and every query gets a `LIMIT` capped at 100 rows.
4. **Safe execution** — SQLite opened read-only (`mode=ro`) plus an
   authorizer that denies writes and a progress-handler guard against
   runaway queries. Defence in depth: even a validator bug can't write.
5. **Retry with repair** — on execution errors (e.g. a guessed column name
   like `customer_name`), the query is automatically repaired and retried,
   up to 3 attempts, with every attempt logged.
6. **Explain + show SQL** — every answer includes a plain-English
   explanation, the schema used, and the exact SQL that ran.

Sample data: a deterministic shop database (12 customers, 12 products,
48 orders across 2025) built by `app/build_db.py`; the CLI builds it
automatically on first run.

## Run it

```bash
python3 app/build_db.py        # (re)build data/shop.db
python3 app/cli.py "Revenue by category"
python3 app/cli.py "Top 5 customers by spending"
python3 app/cli.py "Delete all orders"        # -> blocked, read-only
python3 app/cli.py             # interactive chat loop
python3 eval/run_eval.py       # execution accuracy vs expected values
python3 -m unittest discover -s tests -v
```

No API keys, no dependencies — Python standard library only (`sqlite3`).

## Measured results (26-question eval set, exact expected values)

```text
execution_accuracy=26/26 (100%)  answerable=22/22 (100%)  safety/refusal=4/4 (100%)
```

22 answerable questions (counts, revenue totals/groupings, top-N, stock,
filtered lists) all returned the exact expected value; 3 write attempts
(delete/drop/update) were blocked and 1 unanswerable question was refused
rather than guessed. Latency is ~2–3 ms per question. 10 unit tests pass,
including validator bypass attempts and the retry-repair path. One real bug
the eval caught during development: "spending" contains "pending", so
status filters now match on word boundaries.

## Interview talking point

"The LLM is the easy part — the safety layer is the project: schema
retrieval, a validator that only allows a single capped SELECT, a read-only
connection with a write-denying authorizer, automatic repair-and-retry, and
execution accuracy measured against expected values, not just 'it ran'."

## Next steps

- Swap templates for an LLM generator behind the same validation layer.
- Add few-shot examples retrieved from past correct question→SQL pairs.
- Support follow-ups ("now only for India") with conversation state, and
  chart results instead of returning raw rows.
