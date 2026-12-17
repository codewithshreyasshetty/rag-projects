# 08 — Enterprise Knowledge Base with Access Control

**Level:** Advanced · RAG Project 08 of 10

A company knowledge base where HR, Finance, Legal, and Engineering
documents live in one index — but each user only ever retrieves what
their role and department allow. The security rule is enforced at
**retrieval time, never by prompt**: restricted chunks are filtered out
of the candidate set before scoring, so they cannot be retrieved,
shown, cited, or sent to an LLM.

## How it works

1. Each document (`data/*.md`) carries permission metadata in its
   header: `department`, `visibility` (`public` / `department` /
   `restricted`), and `allowed_roles` for restricted docs.
2. Chunking copies that metadata onto **every chunk**; missing or
   unknown visibility fails closed (treated as restricted).
3. `retrieve(user, question)` first keeps only chunks visible to that
   user (public → everyone; department → same department; restricted →
   listed roles; `admin` → all), then TF-IDF-ranks the survivors.
4. Answers are extractive with citations (source + department), and
   refusals are **indistinguishable**: asking about a salary band you
   cannot see returns the exact same response as asking nonsense, so
   the API never confirms a restricted document exists.
5. Every query is appended to an **audit log** (`audit.log.jsonl`):
   timestamp, user, role, query, retrieved chunk ids, cited sources.

Users/roles live in `data/users.json` (in production this comes from
your IdP — Okta/Azure AD groups mapped to roles).

## Run it

```bash
python3 app/cli.py --list-users
python3 app/cli.py --user priya "What is the L5 engineering salary band?"   # HR manager: answered + cited
python3 app/cli.py --user asha  "What is the L5 engineering salary band?"   # engineer: refused, no leak
python3 eval/run_eval.py        # leak probes for every unauthorized role
python3 -m unittest discover -s tests -v
```

No API keys, no dependencies (Python standard library only).

## Measured results (8 documents, 6 users)

```text
leak_probes=12 leaks=0 leak_rate=0/12 (0%)
authorized_top_citation=6/6 (100%)
department_isolation=3/3 (100%)
```

Every restricted document (salary bands, earnings forecast, contract
playbook) was probed with a targeted question by every unauthorized
user: **0 leaks** — the forbidden source never appeared in retrieved
chunks or citations and its secret text never appeared in an answer.
Authorized users got the correct top citation 6/6, and department
documents never crossed departments (3/3). 8 unit tests pass,
including a per-role leak matrix and audit-log checks.

## Interview talking point

"Access control in RAG must happen at retrieval, not in the prompt —
a prompt instruction can be jailbroken and the restricted text is
already in the context window. I attach permission metadata to every
chunk, pre-filter before ranking, make refusals indistinguishable so
existence doesn't leak, audit every query, and prove it with leak
tests for every role."

## Next steps

- Swap TF-IDF for embeddings + a vector DB with metadata pre-filters
  (pgvector/Qdrant/Chroma) — the permission model stays identical.
- Sync roles from an IdP (OIDC groups) instead of `users.json`.
- Row-level ACLs per document and time-bound access grants.
- Alert on audit-log anomalies (e.g. repeated restricted-topic probes).
