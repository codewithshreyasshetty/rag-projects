# 06 — RAG Evaluation Dashboard

**Level:** Intermediate · RAG Project 06 of 10

You cannot improve a RAG system you do not measure. This project is the
measurement layer: a **golden set** of questions with known relevant
documents and expected answer terms, retrieval + answer metrics, **stored
runs** (SQLite) so configs can be compared over time, **regression
detection**, a **release gate**, and a generated **HTML dashboard**.

## How it works

1. **Golden set** (`eval/golden.json`): 12 questions, each with
   `relevant_docs` (sometimes several — that is what makes recall@k
   meaningful) and `expected_terms` the answer should contain.
2. **Metrics** (`app/evaluate.py`), computed per question then averaged:
   - *hit rate@k* — a relevant doc appears in the top-k;
   - *recall@k* — fraction of all relevant docs retrieved;
   - *MRR* — reciprocal rank of the first relevant doc;
   - *faithfulness* — fraction of answer sentences whose content tokens are
     ≥60% present in the retrieved context (token-overlap stand-in for an
     LLM judge; a refusal makes no claims, so it scores 1.0);
   - *relevance* — fraction of expected terms present in the answer.
3. **Run storage**: every run (name, config, metrics, per-question detail)
   is saved to `eval/runs.db` (SQLite). Compare any two runs; a metric
   dropping more than 0.02 is flagged as a regression.
4. **Release gate** (`eval/gate.json` thresholds): pass/fail per metric,
   CLI exits non-zero on failure so it can guard CI.
5. **Dashboard**: `eval/dashboard.html`, a static page with per-run metric
   bars and gate badges — regenerate it any time from the stored runs.

The retriever under test is a dependency-free TF-IDF pipeline (chunk size,
k and refusal threshold are the config knobs); point the same harness at an
embedding retriever + LLM and nothing else changes.

## Run it

```bash
python3 eval/run_eval.py                 # 3 configs -> store, compare, gate, dashboard
python3 app/cli.py run --name my-config --chunk-size 400 --k 6
python3 app/cli.py list
python3 app/cli.py compare baseline-k4 degraded-k1
python3 app/cli.py gate baseline-k4      # exit 0 = pass, 1 = fail
python3 app/cli.py dashboard             # rewrites eval/dashboard.html
python3 -m unittest discover -s tests -v
```

No API keys or installs needed — Python standard library only.

## Measured results (12-question golden set, 3 documents)

```text
baseline-k4    hit_rate=1.000  recall_at_k=0.958  mrr=1.000  faithfulness=1.000  relevance=0.917
small-chunks   hit_rate=1.000  recall_at_k=0.931  mrr=1.000  faithfulness=1.000  relevance=0.917
degraded-k1    hit_rate=1.000  recall_at_k=0.764  mrr=1.000  faithfulness=1.000  relevance=0.917

compare baseline-k4 -> degraded-k1: regressions=['recall_at_k']
gate baseline-k4    PASS
gate small-chunks   PASS
gate degraded-k1    FAIL ['recall_at_k']
```

Cutting k from 4 to 1 keeps hit rate at 1.000 — the top result is still
right — but recall@k drops 0.958 → 0.764 because multi-document questions
lose their second source. Hit rate alone would have shipped that change;
recall@k + the release gate catch it. Faithfulness is 1.000 because answers
are extractive; the scorer is unit-tested against unsupported claims so it
will bite once an LLM generates the answers.

## Interview talking point

"I evaluate RAG changes against a golden set with hit rate, recall@k, MRR,
faithfulness and relevance, store every run, and gate releases on
thresholds. That caught a k=1 config that looked fine on hit rate but lost
19 points of recall."

## Next steps

- Replace token-overlap faithfulness with an LLM judge (RAGAS-style) and
  add context precision + cost/latency per query to the dashboard.
- Grow the golden set from real user questions and failure cases; version it.
- Run the gate in CI on every retriever/prompt change.
