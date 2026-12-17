# 03 — Hybrid Search + Reranking

**Level:** Intermediate · RAG Project 03 of 10

Keyword search and vector search fail in opposite ways: vectors understand
meaning but blur exact codes, IDs, and SKUs; keywords match exact terms but
miss paraphrases. This project runs both, fuses them, reranks — and measures
each stage against a vector-only baseline.

## How it works

1. **Vector search** — TF-IDF cosine similarity (dependency-free stand-in for
   embeddings). Alphabetic tokens only, so `ERR-4021` collapses to just
   `err` — the classic way semantic search loses exact codes.
2. **BM25 keyword search** — classic BM25 (k1=1.5, b=0.75) whose tokenizer
   keeps `ERR-4021` / `SKU-1005` intact as single tokens.
3. **Reciprocal Rank Fusion** — merges both rankings with
   `score = Σ 1/(60 + rank)`, no score calibration needed.
4. **Reranking** — a lightweight cross-encoder stand-in rescores the top 10
   fused candidates on query/document interaction: exact-code match, phrase
   match, query-term coverage, and title overlap.

Corpus: 32 documents — 10 payment error codes, 8 products with SKUs, and 14
help/runbook docs (`data/corpus.json`).

## Run it

```bash
python3 app/cli.py "ERR-4021"                 # all four modes side by side
python3 app/cli.py "wireless headphones noise cancellation" --mode=hybrid_rerank
python3 eval/run_eval.py                      # recall@5 + MRR per mode
python3 -m unittest discover -s tests -v
```

No API keys, no dependencies — Python standard library only.

## Measured results (32 docs, 20 labelled queries: 6 exact-code, 7 keyword, 7 paraphrase)

```text
vector         recall@5=17/20 (85%)  MRR=0.850  exact-code recall@5=4/6 (67%)
bm25           recall@5=19/20 (95%)  MRR=0.950  exact-code recall@5=6/6 (100%)
hybrid         recall@5=19/20 (95%)  MRR=0.879  exact-code recall@5=6/6 (100%)
hybrid_rerank  recall@5=19/20 (95%)  MRR=0.950  exact-code recall@5=6/6 (100%)
```

The exact-code case is the story: for `ERR-4021`, vector-only doesn't return
the right document in the top 5 at all (every error doc looks alike),
fusion finds it at rank 3, and reranking promotes it to rank 1 — which is
why hybrid MRR (0.879) jumps to 0.950 after reranking. The one query every
mode misses is a pure-synonym paraphrase ("parcel … delivered" vs
"delivery"), exactly where real embeddings would beat TF-IDF. 8 unit tests pass.

## Interview talking point

"Vector search alone missed exact error codes — recall@5 was 67% on code
queries. Adding BM25 and fusing with RRF fixed recall, and a reranker fixed
the ordering, taking MRR from 0.85 to 0.95. I measured each stage separately
instead of only reporting the final number."

## Next steps

- Swap TF-IDF for sentence-transformers embeddings (fixes the synonym miss)
  and the feature reranker for a cross-encoder (e.g. bge-reranker).
- Tune the RRF constant and candidate depth on a larger labelled set.
- Add metadata filters (doc type, date) before fusion.
