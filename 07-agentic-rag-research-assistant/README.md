# 07 — Agentic RAG Research Assistant

**Level:** Advanced · RAG Project 07 of 10

Single-pass RAG fails compound questions: *"What was revenue in 2025 **and**
who is the main competitor?"* needs a database lookup **and** web evidence,
not one document retrieval. This project builds the agent loop around
retrieval — **plan → route → grade → re-retrieve → cited synthesis** — with
step/cost limits and a full trace, dependency-free.

## How it works

1. **Planner** (`app/agent.py`): splits a compound question into
   sub-questions (heuristic split on "and"/";" — an LLM planner is the
   production upgrade, same interface).
2. **Tool routing**: each sub-question goes to the right tool —
   - `database`: metric questions (revenue, headcount, churn, NPS, active
     users) → exact lookup in SQLite loaded from `data/metrics.csv`;
   - `web`: market/competitor/latest questions → a **clearly labelled web
     stub** (`data/web_stub.json`, canned results cited as `[web-stub:...]`;
     swap in Bing/Tavily/Serper behind the same interface);
   - `docs`: everything else → TF-IDF search over `data/*.md`
     (stand-in for embeddings + a vector store).
3. **Evidence grading**: hits are graded A/B/C by score. A query term absent
   from the corpus (e.g. "earnings" when the data says "revenue") penalises
   the grade, because the key concept is missing even if generic terms match.
4. **Re-retrieval**: grade C/none triggers one retry with a synonym-expanded
   query, re-routed — "earnings" → database revenue, "staff" → headcount.
5. **Cited synthesis**: one line per sub-question with its evidence, citation
   (`[db:metrics]`, `[docs:product-roadmap.md]`, `[web-stub:...]`) and grade;
   sub-questions with no reliable evidence say so instead of guessing.
6. **Limits & trace**: `max_steps` and `max_cost` (web calls cost 3 units,
   docs/database 1) bound the loop; hitting a limit is reported as
   `truncated`. Every plan/route/tool/grade/re-retrieve action is in the trace.

## Run it

```bash
python3 app/cli.py "What was Acme revenue in 2025 and what is the churn rate in 2025?"
python3 app/cli.py --trace "What were Acme earnings in 2025 and who is the main competitor?"
python3 app/cli.py --baseline "What was Acme revenue in 2025 and what is the churn rate in 2025?"
python3 app/cli.py --max-steps 1 "What was Acme revenue in 2025 and what is the churn rate in 2025?"
python3 eval/run_eval.py        # fact coverage: agent vs single-pass baseline
python3 -m unittest discover -s tests -v
```

No API keys or installs needed — Python standard library only.

## Measured results (6 compound questions, 12 expected facts)

```text
agent                fact_coverage=12/12 (100%)  avg_steps=2.5  avg_cost=3.2
single-pass baseline fact_coverage=2/12 (17%)    avg_steps=1.0  avg_cost=1.0
```

The baseline (one document retrieval for the whole question) can only find
facts that live in the documents; the numbers live in the database and the
market/competitor facts on the web, so it misses 10 of 12. The agent pays
for that coverage: 2.5 tool steps and 3.2 cost units per question on
average, including re-retrieval on the synonym question ("earnings"/"staff").
That cost/coverage trade-off is exactly what the step and cost limits control.

## Interview talking point

"I built an agentic RAG loop — planner, tool routing across docs/database/
web, evidence grading with re-retrieval, cited synthesis, and step/cost
limits with a full trace. On compound questions it covered 12/12 expected
facts vs 2/12 for single-pass RAG, at 2.5 steps per question."

## Next steps

- Replace the heuristic planner/router with an LLM (structured sub-questions
  and tool choices), keeping the trace and limits.
- Real web search API + page fetching; verify web evidence against a second
  source before grading it A.
- Parallel sub-question execution, result caching, and per-tool latency/cost
  dashboards (see Project 06 for the evaluation harness).
