"""Document Q&A with citations — dependency-free RAG core.

Pipeline: load documents (txt/md, PDF if PyMuPDF is installed) keeping
file + page metadata -> chunk with overlap -> TF-IDF index (a transparent
stand-in for embeddings that runs anywhere) -> retrieve top-k -> answer
extractively from the retrieved chunks only, with citations, and refuse
("I don't know") when retrieval evidence is weak.
"""
from __future__ import annotations

import math
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

STOP = set("a an the is are was were be been to of in on for and or with as at by from that this it its how many much what when where who can could do does did i you we they get give tell me my your".split())
TOKEN = re.compile(r"[a-z0-9]+")


def tokens(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP and len(t) > 1]


@dataclass
class Chunk:
    text: str
    source: str          # file name
    page: int            # 1-based page (1 for plain text files)
    index: int = 0
    vector: dict = field(default_factory=dict)


def load_document(path: Path) -> list[tuple[str, int]]:
    """Return [(page_text, page_number), ...]."""
    if path.suffix.lower() == ".pdf":
        try:
            import fitz  # PyMuPDF, optional
        except ImportError as e:
            raise RuntimeError("PDF support needs PyMuPDF: pip install pymupdf") from e
        with fitz.open(path) as doc:
            return [(page.get_text(), i + 1) for i, page in enumerate(doc)]
    return [(path.read_text(encoding="utf-8", errors="ignore"), 1)]


def chunk_text(text: str, size: int = 600, overlap: int = 120) -> list[str]:
    """Character chunks with overlap, snapped to sentence/space boundaries."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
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


class RagIndex:
    def __init__(self, chunk_size: int = 600, overlap: int = 120):
        self.chunk_size, self.overlap = chunk_size, overlap
        self.chunks: list[Chunk] = []
        self.idf: dict[str, float] = {}

    def add_document(self, path: Path) -> int:
        added = 0
        for page_text, page in load_document(path):
            for piece in chunk_text(page_text, self.chunk_size, self.overlap):
                self.chunks.append(Chunk(piece, path.name, page, len(self.chunks)))
                added += 1
        self._build()
        return added

    def add_text(self, name: str, text: str, page: int = 1) -> int:
        added = 0
        for piece in chunk_text(text, self.chunk_size, self.overlap):
            self.chunks.append(Chunk(piece, name, page, len(self.chunks)))
            added += 1
        self._build()
        return added

    def _build(self) -> None:
        n = len(self.chunks) or 1
        df = Counter()
        counts = []
        for c in self.chunks:
            cnt = Counter(tokens(c.text))
            counts.append(cnt)
            df.update(cnt.keys())
        self.idf = {t: math.log((n + 1) / (d + 1)) + 1.0 for t, d in df.items()}
        for c, cnt in zip(self.chunks, counts):
            vec = {t: (1 + math.log(v)) * self.idf[t] for t, v in cnt.items()}
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            c.vector = {t: v / norm for t, v in vec.items()}

    def retrieve(self, question: str, k: int = 4) -> list[tuple[Chunk, float]]:
        q = Counter(tokens(question))
        if not q or not self.chunks:
            return []
        qvec = {t: (1 + math.log(v)) * self.idf.get(t, 0.0) for t, v in q.items()}
        norm = math.sqrt(sum(v * v for v in qvec.values())) or 1.0
        qvec = {t: v / norm for t, v in qvec.items()}
        scored = [(c, sum(qvec.get(t, 0.0) * w for t, w in c.vector.items())) for c in self.chunks]
        scored.sort(key=lambda x: x[1], reverse=True)
        return [(c, round(s, 4)) for c, s in scored[:k] if s > 0]

    def answer(self, question: str, k: int = 4, min_score: float = 0.08) -> dict:
        started = time.perf_counter()
        hits = self.retrieve(question, k)
        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        if not hits or hits[0][1] < min_score:
            return {"answer": "I don't know — the documents don't contain enough evidence to answer that.",
                    "citations": [], "retrieved": [], "refused": True, "latency_ms": latency_ms}
        # Extractive answer: best-matching sentences from the top chunks.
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
            key = (chunk.source, chunk.page)
            if key not in seen:
                seen.add(key)
                citations.append({"source": chunk.source, "page": chunk.page})
        answer = " ".join(s for s, _ in picked[:3])
        return {"answer": answer, "citations": citations, "refused": False,
                "retrieved": [{"source": c.source, "page": c.page, "score": s, "text": c.text}
                              for c, s in hits],
                "latency_ms": latency_ms}
