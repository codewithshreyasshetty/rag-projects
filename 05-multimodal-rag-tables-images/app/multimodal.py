"""Multimodal RAG over text, tables and image/chart descriptions.

Dependency-free core: parse documents keeping tables whole as Markdown and
figures as captioned descriptions (the stand-in for a vision model's output),
index every part with TF-IDF, retrieve across modalities, and answer with
page + table/figure citations. A naive text-only baseline (tables flattened
and chunked, images dropped, headers separated from rows) is included so the
eval can measure what keeping structure buys you.

Document format (see data/*.md):
    <!-- page: 2 -->                      page marker
    Table 1: Revenue by quarter           caption line, then a Markdown table
    | Quarter | Revenue | ...
    [Figure 1: Active users chart] The chart shows ...   figure + description
    Anything else is paragraph text.
"""
from __future__ import annotations

import math
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

STOP = set("a an the is are was were be been to of in on for and or with as at by from that this it its how many much what when where who can could do does did i you we they get give tell me my your".split())
TOKEN = re.compile(r"[a-z0-9][a-z0-9.%$-]*")
# Small query-normalisation map: "third quarter" should find the Q3 row.
SYNONYMS = {"first": "q1", "second": "q2", "third": "q3", "fourth": "q4",
            "engineers": "engineering", "salespeople": "sales",
            "users": "active users", "cost": "price", "costs": "price"}


def tokens(text: str, expand: bool = False) -> list[str]:
    out = [t for t in TOKEN.findall(text.lower()) if t not in STOP and len(t) > 1]
    if expand:
        for t in list(out):
            if t in SYNONYMS:
                out += SYNONYMS[t].split()
    return out


@dataclass
class Part:
    kind: str            # "text" | "table" | "image"
    text: str
    source: str
    page: int
    label: str = ""      # "Table 1" / "Figure 2" / "" for text
    vector: dict = field(default_factory=dict)

    def citation(self) -> dict:
        return {"source": self.source, "page": self.page,
                "kind": self.kind, "label": self.label}


def parse_document(path: Path) -> list[Part]:
    """Split a document into text / table (kept whole) / image parts."""
    parts, page, buf = [], 1, []

    def flush_text():
        text = " ".join(buf).strip()
        buf.clear()
        if text:
            parts.append(Part("text", text, path.name, page))

    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        m = re.match(r"<!--\s*page:\s*(\d+)\s*-->", line)
        cap = re.match(r"(Table\s+\d+)\s*:\s*(.*)", line)
        fig = re.match(r"\[(Figure\s+\d+)\s*:\s*([^\]]+)\]\s*(.*)", line)
        if m:
            flush_text(); page = int(m.group(1)); i += 1
        elif cap:  # caption + the Markdown table that follows, kept whole
            flush_text()
            rows = []
            i += 1
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(lines[i].strip()); i += 1
            text = f"{cap.group(1)}: {cap.group(2)}\n" + "\n".join(rows)
            parts.append(Part("table", text, path.name, page, cap.group(1)))
        elif fig:  # figure caption + description (vision-model stand-in)
            flush_text()
            desc = [fig.group(3)] if fig.group(3) else []
            i += 1
            while i < len(lines) and lines[i].strip() and not lines[i].strip().startswith(("|", "[", "<!--")) \
                    and not re.match(r"Table\s+\d+\s*:", lines[i].strip()):
                desc.append(lines[i].strip()); i += 1
            text = f"{fig.group(1)}: {fig.group(2)}. " + " ".join(desc)
            parts.append(Part("image", text.strip(), path.name, page, fig.group(1)))
        elif not line:
            flush_text(); i += 1
        else:
            buf.append(line.lstrip("# ").strip()); i += 1
    flush_text()
    return parts


def parse_table(text: str) -> tuple[list[str], list[list[str]]]:
    rows = [[c.strip() for c in r.strip("|").split("|")]
            for r in text.splitlines() if r.strip().startswith("|")]
    rows = [r for r in rows if not all(set(c) <= set("-: ") for c in r)]
    return (rows[0], rows[1:]) if rows else ([], [])


class MultimodalIndex:
    """TF-IDF over parts. baseline=True builds the naive text-only index:
    tables flattened to plain text and chunked at 120 chars (headers get
    separated from rows), images dropped entirely."""

    def __init__(self, baseline: bool = False):
        self.baseline = baseline
        self.parts: list[Part] = []
        self.idf: dict[str, float] = {}

    def add_document(self, path: Path) -> int:
        added = 0
        for part in parse_document(path):
            if self.baseline:
                if part.kind == "image":
                    continue
                flat = re.sub(r"[|\n]+", " ", part.text)
                flat = re.sub(r"-{2,}", " ", flat)
                for j in range(0, len(flat), 120):
                    piece = flat[j:j + 120].strip()
                    if piece:
                        self.parts.append(Part("text", piece, part.source, part.page))
                        added += 1
            else:
                self.parts.append(part); added += 1
        self._build()
        return added

    def _build(self) -> None:
        n = len(self.parts) or 1
        df, counts = Counter(), []
        for p in self.parts:
            cnt = Counter(tokens(p.text)); counts.append(cnt); df.update(cnt.keys())
        self.idf = {t: math.log((n + 1) / (d + 1)) + 1.0 for t, d in df.items()}
        for p, cnt in zip(self.parts, counts):
            vec = {t: (1 + math.log(v)) * self.idf[t] for t, v in cnt.items()}
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            p.vector = {t: v / norm for t, v in vec.items()}

    def retrieve(self, question: str, k: int = 4,
                 kinds: tuple[str, ...] | None = None) -> list[tuple[Part, float]]:
        q = Counter(tokens(question, expand=not self.baseline))
        if not q or not self.parts:
            return []
        qvec = {t: (1 + math.log(v)) * self.idf.get(t, 0.0) for t, v in q.items()}
        norm = math.sqrt(sum(v * v for v in qvec.values())) or 1.0
        qvec = {t: v / norm for t, v in qvec.items()}
        scored = [(p, sum(qvec.get(t, 0.0) * w for t, w in p.vector.items()))
                  for p in self.parts if kinds is None or p.kind in kinds]
        scored.sort(key=lambda x: x[1], reverse=True)
        return [(p, round(s, 4)) for p, s in scored[:k] if s > 0]

    def _answer_from(self, part: Part, question: str) -> str:
        qterms = set(tokens(question, expand=not self.baseline))
        if part.kind == "table" and not self.baseline:
            header, rows = parse_table(part.text)
            if rows:
                def row_score(r):
                    cells = set(tokens(" ".join(r), expand=True))
                    head = set(tokens(" ".join(header)))
                    return len(qterms & cells) * 2 + len(qterms & head)
                best = max(rows, key=row_score)
                pairs = ", ".join(f"{h} = {v}" for h, v in zip(header, best))
                caption = part.text.splitlines()[0]
                return f"From {caption} — {best[0]}: {pairs}."
        sentences = re.split(r"(?<=[.!?])\s+", part.text.replace("\n", " "))
        ranked = sorted(sentences, key=lambda s: len(qterms & set(tokens(s))), reverse=True)
        picked = [s.strip() for s in ranked[:2]
                  if len(qterms & set(tokens(s))) >= 2]
        return " ".join(picked)

    def answer(self, question: str, k: int = 4, min_score: float = 0.08) -> dict:
        started = time.perf_counter()
        hits = self.retrieve(question, k)
        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        retrieved = [{"source": p.source, "page": p.page, "kind": p.kind,
                      "label": p.label, "score": s, "text": p.text} for p, s in hits]
        if not hits or hits[0][1] < min_score:
            return {"answer": "I don't know — no text, table or figure contains enough evidence.",
                    "citations": [], "retrieved": retrieved, "refused": True,
                    "latency_ms": latency_ms}
        # Answer from the best hit that yields an extract; cite it precisely.
        for part, _ in hits:
            text = self._answer_from(part, question)
            if text:
                where = f"{part.label}, " if part.label else ""
                return {"answer": text, "citations": [part.citation()],
                        "citation_text": f"[{where}{part.source}, p.{part.page}]",
                        "retrieved": retrieved, "refused": False,
                        "latency_ms": latency_ms}
        return {"answer": "I don't know — retrieved parts did not contain an answer.",
                "citations": [], "retrieved": retrieved, "refused": True,
                "latency_ms": latency_ms}
