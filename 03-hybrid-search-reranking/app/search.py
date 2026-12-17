"""Hybrid search with reranking — dependency-free retrieval core.

Two retrievers over the same corpus:
  * TF-IDF "vector" search (stand-in for embeddings; alphabetic tokens only,
    so exact codes like ERR-4021 collapse to just 'err' — the classic
    weakness of semantic search on IDs, SKUs, and error codes)
  * BM25 keyword search (keeps alphanumeric codes intact as single tokens)
Results are fused with Reciprocal Rank Fusion, then a lightweight reranker
(exact-code match, phrase match, query-term coverage, title overlap — a
transparent stand-in for a cross-encoder) reorders the top candidates.
"""
from __future__ import annotations

import json
import math
import re
import time
from collections import Counter
from pathlib import Path

STOP = set("a an the is are was were be been to of in on for and or with as at by from that this it its how what when where who can do does i you we they my your".split())
WORD = re.compile(r"[a-z]+")
CODE_TOKEN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
CODE = re.compile(r"\b[a-z]{2,}-\d+\b")


def vector_tokens(text: str) -> list[str]:
    """Alphabetic tokens only: numbers/codes are dropped, like many embedding pipelines."""
    return [t for t in WORD.findall(text.lower()) if t not in STOP and len(t) > 1]


def bm25_tokens(text: str) -> list[str]:
    """Keeps ERR-4021 / SKU-1005 as single tokens, plus their split parts."""
    out = []
    for tok in CODE_TOKEN.findall(text.lower()):
        if tok in STOP or len(tok) < 2:
            continue
        out.append(tok)
        if "-" in tok:
            out.extend(p for p in tok.split("-") if len(p) > 1)
    return out


class HybridSearch:
    def __init__(self, docs: list[dict]):
        self.docs = docs
        n = len(docs) or 1
        # TF-IDF vectors
        df, counts = Counter(), []
        for d in docs:
            cnt = Counter(vector_tokens(d["title"] + " " + d["body"]))
            counts.append(cnt)
            df.update(cnt.keys())
        self.idf = {t: math.log((n + 1) / (d + 1)) + 1.0 for t, d in df.items()}
        self.vectors = []
        for cnt in counts:
            vec = {t: (1 + math.log(v)) * self.idf[t] for t, v in cnt.items()}
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            self.vectors.append({t: v / norm for t, v in vec.items()})
        # BM25 index
        self.bm25_counts = [Counter(bm25_tokens(d["id"] + " " + d["title"] + " " + d["body"]))
                            for d in docs]
        self.doc_len = [sum(c.values()) for c in self.bm25_counts]
        self.avg_len = sum(self.doc_len) / n
        bdf = Counter()
        for cnt in self.bm25_counts:
            bdf.update(cnt.keys())
        self.bm25_idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in bdf.items()}

    @classmethod
    def from_file(cls, path: Path) -> "HybridSearch":
        return cls(json.loads(path.read_text(encoding="utf-8")))

    def vector_search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        q = Counter(vector_tokens(query))
        if not q:
            return []
        qvec = {t: (1 + math.log(v)) * self.idf.get(t, 0.0) for t, v in q.items()}
        norm = math.sqrt(sum(v * v for v in qvec.values())) or 1.0
        qvec = {t: v / norm for t, v in qvec.items()}
        scored = [(i, sum(qvec.get(t, 0.0) * w for t, w in vec.items()))
                  for i, vec in enumerate(self.vectors)]
        return sorted((s for s in scored if s[1] > 0), key=lambda x: -x[1])[:k]

    def bm25_search(self, query: str, k: int = 10, k1: float = 1.5, b: float = 0.75) -> list[tuple[int, float]]:
        terms = set(bm25_tokens(query))
        if not terms:
            return []
        scored = []
        for i, cnt in enumerate(self.bm25_counts):
            score = 0.0
            for t in terms:
                tf = cnt.get(t, 0)
                if tf:
                    denom = tf + k1 * (1 - b + b * self.doc_len[i] / self.avg_len)
                    score += self.bm25_idf.get(t, 0.0) * tf * (k1 + 1) / denom
            if score > 0:
                scored.append((i, score))
        return sorted(scored, key=lambda x: -x[1])[:k]

    @staticmethod
    def rrf(rankings: list[list[tuple[int, float]]], k: int = 60) -> list[tuple[int, float]]:
        """Reciprocal Rank Fusion: score = sum of 1/(k + rank) across rankings."""
        fused: dict[int, float] = {}
        for ranking in rankings:
            for rank, (idx, _) in enumerate(ranking, start=1):
                fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank)
        return sorted(fused.items(), key=lambda x: -x[1])

    def rerank(self, query: str, candidates: list[tuple[int, float]]) -> list[tuple[int, float]]:
        """Cross-encoder stand-in: score query/document interaction features."""
        q_terms = set(vector_tokens(query)) | set(CODE.findall(query.lower()))
        phrase = " ".join(vector_tokens(query))
        codes = set(CODE.findall(query.lower()))
        out = []
        for idx, fused in candidates:
            doc = self.docs[idx]
            text = (doc["id"] + " " + doc["title"] + " " + doc["body"]).lower()
            title_terms = set(vector_tokens(doc["title"]))
            coverage = (len(q_terms & set(bm25_tokens(text))) / len(q_terms)) if q_terms else 0
            score = fused * 10 + coverage * 2.0 + 0.5 * len(q_terms & title_terms)
            if codes & set(CODE.findall(text)):
                score += 3.0                      # exact code/ID match wins
            if len(phrase) > 8 and phrase in text:
                score += 1.0                      # exact phrase match
            out.append((idx, round(score, 4)))
        return sorted(out, key=lambda x: -x[1])

    def search(self, query: str, k: int = 5, mode: str = "hybrid_rerank") -> list[dict]:
        started = time.perf_counter()
        if mode == "vector":
            ranked = self.vector_search(query, k)
        elif mode == "bm25":
            ranked = self.bm25_search(query, k)
        elif mode == "hybrid":
            ranked = self.rrf([self.vector_search(query, 20),
                               self.bm25_search(query, 20)])[:k]
        elif mode == "hybrid_rerank":
            fused = self.rrf([self.vector_search(query, 20),
                              self.bm25_search(query, 20)])[:10]
            ranked = self.rerank(query, fused)[:k]
        else:
            raise ValueError(f"unknown mode: {mode}")
        latency = round((time.perf_counter() - started) * 1000, 2)
        return [{"id": self.docs[i]["id"], "title": self.docs[i]["title"],
                 "score": round(s, 4), "mode": mode, "latency_ms": latency}
                for i, s in ranked]
