# 09 — Codebase Q&A Assistant

**Level:** Advanced · RAG Project 09 of 10

Ask questions about a repository — "Where is the webhook signature
verified?" — and get the exact symbol with a `file.py:start-end`
citation. Code is chunked by **structure, not character count**: one
chunk per function, class, and method.

## How it works

1. **AST chunking:** Python's `ast` module parses each file; every
   function/class/method becomes a chunk with metadata — file,
   qualified symbol (`Order.total_paise`), kind, exact start/end
   lines, docstring, and source segment. Plus one module-level chunk.
2. **Identifier-aware tokenisation:** `verify_webhook_signature` and
   `createSessionToken` split into words, so natural-language
   questions match code identifiers.
3. **Hybrid retrieval:** score = 0.6 × TF-IDF cosine (docstrings +
   code) + 0.4 × exact keyword overlap, with a bonus when the
   question names the symbol exactly. Code questions are half
   semantic, half literal — hybrid covers both.
4. **Answers cite file + line ranges** for the top symbols.
5. **Incremental re-indexing:** files are SHA-256 hashed into
   `.index-state.json`; only added/changed files are re-parsed and
   deleted files drop their chunks, so re-indexing a large repo
   after a small commit is near-instant.

A sample shop codebase (models, payments, inventory, auth, api,
utils) is included in `sample_repo/`; point `--repo` at any Python
project.

## Run it

```bash
python3 app/cli.py "Where is the webhook signature verified?"
python3 app/cli.py "How are passwords hashed with a salt?"
python3 app/cli.py --reindex                 # index stats (incremental)
python3 app/cli.py --repo /path/to/repo "Where is retry logic?"
python3 eval/run_eval.py                     # correct-file / symbol rates
python3 -m unittest discover -s tests -v
```

No API keys, no dependencies (Python standard library only).

## Measured results (sample repo: 7 files, 27 chunks, 10 labelled questions)

```text
indexed files=7 chunks=27
correct_file@1=10/10 (100%)  correct_file@3=10/10 (100%)  exact_symbol@1=8/10 (80%)
```

The right file ranked first for all 10 questions; the exact symbol
ranked first for 8/10 (the other two returned a closely related
symbol in the same file). Incremental indexing is covered by tests:
a no-change re-index re-parses 0 files, editing one file re-parses
exactly 1, and deleting a file removes its chunks. 9 unit tests pass.

## Interview talking point

"For code, chunking by lines or characters cuts functions in half.
I chunk on the AST so each unit is a complete symbol with file and
line metadata, retrieve with a hybrid of TF-IDF and exact identifier
matching, and re-index incrementally by file hash — the same pattern
as Cursor/Copilot-style codebase indexing, minus the embeddings."

## Next steps

- Swap TF-IDF for code embeddings (Voyage code / CodeBERT) + FAISS,
  keeping the keyword half of the hybrid score.
- Multi-language parsing with tree-sitter; follow imports/call graph
  to expand retrieved context.
- Generate answers with an LLM constrained to the retrieved symbols.
- Git-hook re-indexing on commit; per-branch indexes.
