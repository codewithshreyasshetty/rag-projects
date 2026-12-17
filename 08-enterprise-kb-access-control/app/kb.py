"""Enterprise KB with access control — dependency-free RAG core.

Security model (the point of this project):
- Every document carries permission metadata (department, visibility,
  allowed_roles); every chunk inherits it at ingestion time.
- Retrieval filters by the caller's permissions BEFORE scoring, so a
  restricted chunk is never retrieved, never shown, never cited, and
  never reaches any prompt. This is retrieval-time enforcement, not a
  prompt instruction like "please don't reveal salaries".
- Refusals are indistinguishable: "no such document" and "document
  exists but you may not see it" produce the exact same response, so
  the API does not leak the existence of restricted content.
- Every query is written to an audit log (who, role, query, chunk ids
  returned, outcome) for later review.

TF-IDF is a transparent stand-in for embeddings; swap in
sentence-transformers + a vector DB with metadata filters (Chroma,
pgvector, Qdrant all support pre-filtering) for production scale.
"""
from __future__ import annotations

import json
import math
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

STOP = set("a an the is are was were be been to of in on for and or with as at by from that this it its how many much what when where who can could do does did i you we they get give tell me my your".split())
TOKEN = re.compile(r"[a-z0-9]+")


def tokens(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP and len(t) > 1]


@dataclass
class User:
    user_id: str
    role: str
    department: str


@dataclass
class Chunk:
    chunk_id: str
    text: str
    source: str
    department: str
    visibility: str            # public | department | restricted
    allowed_roles: tuple = ()  # for restricted docs
    vector: dict = field(default_factory=dict)

    def visible_to(self, user: User) -> bool:
        if user.role == "admin" or self.visibility == "public":
            return True
        if self.visibility == "department":
            return user.department == self.department
        return user.role in self.allowed_roles  # restricted


def parse_document(path: Path) -> tuple[dict, str]:
    """Documents are Markdown with a simple --- key: value --- header."""
    raw = path.read_text(encoding="utf-8")
    meta, body = {}, raw
    if raw.startswith("---"):
        head, _, body = raw[3:].partition("\n---")
        for line in head.strip().splitlines():
            key, _, value = line.partition(":")
            meta[key.strip()] = value.strip()
    meta["allowed_roles"] = tuple(r.strip() for r in meta.get("allowed_roles", "").split(",") if r.strip())
    return meta, body.strip()


def chunk_text(text: str, size: int = 500, overlap: int = 100) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = max(text.rfind(". ", start, end), text.rfind(" ", start, end))
            if cut > start + size // 2:
                end = cut + 1
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [c for c in chunks if c]


class KnowledgeBase:
    def __init__(self, audit_path: Path | None = None):
        self.chunks: list[Chunk] = []
        self.idf: dict[str, float] = {}
        self.audit_path = audit_path
        self.audit_log: list[dict] = []

    def add_document(self, path: Path) -> int:
        meta, body = parse_document(path)
        added = 0
        for i, piece in enumerate(chunk_text(body)):
            self.chunks.append(Chunk(
                chunk_id=f"{path.stem}#{i}", text=piece, source=path.name,
                department=meta.get("department", "general"),
                visibility=meta.get("visibility", "restricted"),  # fail closed
                allowed_roles=meta["allowed_roles"]))
            added += 1
        self._build()
        return added

    def _build(self) -> None:
        # IDF is computed over the whole corpus; it only affects ranking
        # among already-permitted chunks, never visibility.
        n = len(self.chunks) or 1
        df, counts = Counter(), []
        for c in self.chunks:
            cnt = Counter(tokens(c.text))
            counts.append(cnt)
            df.update(cnt.keys())
        self.idf = {t: math.log((n + 1) / (d + 1)) + 1.0 for t, d in df.items()}
        for c, cnt in zip(self.chunks, counts):
            vec = {t: (1 + math.log(v)) * self.idf[t] for t, v in cnt.items()}
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            c.vector = {t: v / norm for t, v in vec.items()}

    def retrieve(self, user: User, question: str, k: int = 4) -> list[tuple[Chunk, float]]:
        """Permission filter FIRST, scoring second. Restricted chunks are
        excluded from the candidate set entirely."""
        permitted = [c for c in self.chunks if c.visible_to(user)]
        q = Counter(tokens(question))
        if not q or not permitted:
            return []
        qvec = {t: (1 + math.log(v)) * self.idf.get(t, 0.0) for t, v in q.items()}
        norm = math.sqrt(sum(v * v for v in qvec.values())) or 1.0
        qvec = {t: v / norm for t, v in qvec.items()}
        scored = [(c, sum(qvec.get(t, 0.0) * w for t, w in c.vector.items()))
                  for c in permitted]
        scored.sort(key=lambda x: x[1], reverse=True)
        return [(c, round(s, 4)) for c, s in scored[:k] if s > 0]

    def answer(self, user: User, question: str, k: int = 4, min_score: float = 0.08) -> dict:
        started = time.perf_counter()
        hits = self.retrieve(user, question, k)
        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        if not hits or hits[0][1] < min_score:
            result = {"answer": "I don't know — no document you have access to "
                                "contains enough evidence to answer that.",
                      "citations": [], "retrieved": [], "refused": True,
                      "latency_ms": latency_ms}
        else:
            qterms = set(tokens(question))
            picked: list[tuple[str, Chunk]] = []
            for chunk, score in hits[:3]:
                if score < 0.5 * hits[0][1]:
                    continue
                sentences = re.split(r"(?<=[.!?])\s+", chunk.text)
                ranked = sorted(sentences, key=lambda s: len(qterms & set(tokens(s))), reverse=True)
                for s in ranked[:2]:
                    if len(qterms & set(tokens(s))) >= 2 and s not in [p[0] for p in picked]:
                        picked.append((s.strip(), chunk))
                if len(picked) >= 3:
                    break
            citations, seen = [], set()
            for _, chunk in picked:
                if chunk.source not in seen:
                    seen.add(chunk.source)
                    citations.append({"source": chunk.source, "department": chunk.department,
                                      "chunk_id": chunk.chunk_id})
            result = {"answer": " ".join(s for s, _ in picked[:3]),
                      "citations": citations, "refused": False,
                      "retrieved": [{"chunk_id": c.chunk_id, "source": c.source,
                                     "department": c.department, "score": s, "text": c.text}
                                    for c, s in hits],
                      "latency_ms": latency_ms}
        self._audit(user, question, result)
        return result

    def _audit(self, user: User, question: str, result: dict) -> None:
        entry = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 "user": user.user_id, "role": user.role, "department": user.department,
                 "query": question, "refused": result["refused"],
                 "retrieved_chunk_ids": [r["chunk_id"] for r in result["retrieved"]],
                 "cited_sources": [c["source"] for c in result["citations"]],
                 "latency_ms": result["latency_ms"]}
        self.audit_log.append(entry)
        if self.audit_path:
            with open(self.audit_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")


def load_users(path: Path) -> dict[str, User]:
    return {uid: User(uid, u["role"], u["department"])
            for uid, u in json.loads(path.read_text(encoding="utf-8")).items()}


def build_kb(root: Path, audit_path: Path | None = None) -> KnowledgeBase:
    kb = KnowledgeBase(audit_path=audit_path)
    for doc in sorted((root / "data").glob("*.md")):
        kb.add_document(doc)
    return kb
