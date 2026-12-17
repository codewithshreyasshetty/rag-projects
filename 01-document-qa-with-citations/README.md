# 01 — Document Q&A with Citations

**Level:** Beginner · RAG Project 01 of 10

A chat app where users ask questions over documents. Answers come **only**
from the documents, every answer shows its source file and page, and the app
says **"I don't know"** when the evidence is missing.

## How it works

1. Extract text per page, keeping metadata (file name, page number).
2. Split into chunks with overlap, keeping the metadata.
3. Index chunks (TF-IDF vectors — a transparent, dependency-free stand-in
   for embeddings; swap in sentence-transformers + Chroma/FAISS for scale).
4. Retrieve the top-k chunks for the question.
5. Answer extractively from those chunks only, with citations, and show the
   retrieved chunks with their scores.
6. Refusal rule: if the best retrieval score is below the threshold, refuse
   instead of hallucinating.

PDFs are supported when PyMuPDF is installed (`pip install pymupdf`);
`.txt` / `.md` work with the Python standard library only.

## Run it

```bash
python3 app/server.py          # web UI + API at http://localhost:8000
python3 app/cli.py "How many days of paid annual leave do employees get?"
python3 app/cli.py "What is the capital of France?"   # -> refuses
python3 eval/run_eval.py       # hit rate@4 + refusal accuracy by chunk size
python3 -m unittest discover -s tests -v
```

## Measured results (sample data, 12-question eval set)

```text
chunk_size=  300  hit_rate@4=10/10 (100%)  refusal_accuracy=2/2 (100%)
chunk_size=  600  hit_rate@4=10/10 (100%)  refusal_accuracy=2/2 (100%)
chunk_size= 1000  hit_rate@4=10/10 (100%)  refusal_accuracy=2/2 (100%)
```

All three chunk sizes retrieved the right document on this small corpus;
600 characters was kept as the default for a balance of context and
precision. Latency per query is under 1 ms locally (logged in every response).

## Interview talking point

"I tested three chunk sizes on an eval set and tracked hit rate@k. The app
refuses to answer when retrieved evidence is weak, so it avoids
hallucinations, and every answer carries file + page citations."

## Next steps

- Swap TF-IDF for embeddings (sentence-transformers) + Chroma/FAISS.
- Generate answers with an LLM constrained to the retrieved context.
- Grow the eval set to 50+ questions and track faithfulness + cost/query.
