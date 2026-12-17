# 05 — Multimodal RAG: Tables & Images

**Level:** Intermediate · RAG Project 05 of 10

Real documents are not plain text: the numbers live in tables and the trends
live in charts. This project parses documents into **text, table and image
parts**, keeps each table whole as Markdown, indexes figure/chart
descriptions alongside the text, and answers with **page + table/figure
citations** (e.g. `[Table 1, quarterly-report.md, p.1]`).

## How it works

1. **Parse** (`app/multimodal.py`): page markers, `Table N:` captions followed
   by a Markdown table (kept as one part, never split across chunks), and
   `[Figure N: caption] description` blocks. The figure description is the
   dependency-free stand-in for a vision model's output — in production you
   would generate it with a VLM (e.g. GPT-4o / Qwen-VL) at ingestion time.
2. **Index** every part with TF-IDF (stand-in for text + image embeddings;
   swap in sentence-transformers / CLIP + Chroma/FAISS for scale), keeping
   `kind`, `label`, `source` and `page` metadata. Retrieval can filter by kind.
3. **Answer**: for a table hit, score rows against the question (with header
   context and small normalisation, e.g. "third quarter" → `Q3`) and return
   the winning row as `header = value` pairs; for text/figure hits, extract
   the best-matching sentences. Refuses when evidence is weak.
4. **Baseline** for comparison: the naive text-only pipeline — tables
   flattened to plain text and chunked at 120 characters (headers separated
   from rows), images dropped entirely.

## Run it

```bash
python3 app/cli.py "What was revenue in the third quarter of 2025?"
python3 app/cli.py "Which region has the highest customer satisfaction?"
python3 app/cli.py --baseline "What was revenue in the third quarter of 2025?"
python3 eval/run_eval.py        # value accuracy by modality, both pipelines
python3 -m unittest discover -s tests -v
```

No API keys or installs needed — Python standard library only.

## Measured results (sample data, 11-question eval set)

```text
multimodal         accuracy=11/11 (100%)  table=6/6  image=3/3  text=2/2  parts=14
text-only baseline accuracy=4/11 (36%)    table=2/6  image=0/3  text=2/2  parts=19
```

A correct answer must contain the expected value (and, for the multimodal
pipeline, cite the right table/figure). Flattening tables loses the
header↔row link, so the baseline returns the wrong row's numbers; dropping
images makes every chart question unanswerable. Keeping structure is worth
+64 points on this set. Latency per query is under 0.1 ms locally.

## Interview talking point

"I keep tables whole as Markdown and index chart descriptions next to the
text, so answers cite the exact table or figure and page. On my eval set
that took table/figure question accuracy from 36% for a text-only pipeline
to 100%."

## Next steps

- Generate figure descriptions with a vision model; parse real PDFs with a
  layout-aware parser (Docling / PyMuPDF) instead of the marker format.
- Embed tables, text and images into one vector space (CLIP-style) and
  rerank across modalities.
- Grow the eval set with multi-hop questions that join a table and a chart.
